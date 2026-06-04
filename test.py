import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"

    # 三个"主参数"给了显式默认；其余都从 **kwargs 里取
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        super().__init__(**kwargs)  # 调 PretrainedConfig 初始化(处理 HF 通用配置字段、存进对象)

        # ===== 模型基本结构 =====
        self.hidden_size = hidden_size  # 隐藏维度(每个 token 向量的维度)，默认 768
        self.num_hidden_layers = num_hidden_layers  # Transformer block 层数，默认 8
        self.use_moe = use_moe  # FFN 用不用 MoE；False=普通 FeedForward，默认 False
        self.dropout = kwargs.get("dropout", 0.0)  # dropout 比例，默认 0(不丢)
        self.vocab_size = kwargs.get("vocab_size", 6400)  # 词表大小，默认 6400(MiniMind 的小词表)
        self.bos_token_id = kwargs.get("bos_token_id", 1)  # 句首标记 id
        self.eos_token_id = kwargs.get("eos_token_id", 2)  # 句尾标记 id(生成遇到它就停)

        # ===== 注意力相关 =====
        self.flash_attn = kwargs.get("flash_attn", True)  # 是否用 Flash Attention(SDPA 快速内核)，默认开
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)  # query 头数，默认 8
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)  # KV 头数(GQA，比 query 少)，默认 4 → 每2个query共享1组KV
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)  # 每个头的维度，默认 768//8=96

        # ===== FFN / 激活 =====
        self.hidden_act = kwargs.get("hidden_act", 'silu')  # FFN 激活函数名(经 ACT2FN 查表)，默认 silu
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(
            hidden_size * math.pi / 64) * 64)  # FFN 中间维，默认 π×hidden 凑到64倍数=2432

        # ===== 位置编码(RoPE) =====
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)  # 最长序列/RoPE 表预算长度，默认 32768
        self.rope_theta = kwargs.get("rope_theta", 1e6)  # RoPE 频率底数，默认 1e6(越大越利于长序列)

        # ===== 归一化 / 权重绑定 =====
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)  # RMSNorm 防除0的 eps
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)  # 绑定词嵌入与输出头权重，默认 True

        # ===== 推理时 RoPE 扩展(YaRN) =====
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)  # 推理时是否用 YaRN 扩上下文，默认 False
        self.rope_scaling = {  # True → 填一份 YaRN 配置；False → None(用原生 RoPE)
            "beta_fast": 32, "beta_slow": 1,  # YaRN 频率过渡区间的两个边界
            "factor": 16,  # 扩展倍数(2048 → ~32768)
            "original_max_position_embeddings": 2048,  # 模型原始训练长度
            "attention_factor": 1.0,  # YaRN 的注意力缩放系数
            "type": "yarn"
        } if self.inference_rope_scaling else None

        # ===== MoE 专属(use_moe=False 时这些被忽略) =====
        self.num_experts = kwargs.get("num_experts", 4)  # 专家数量，默认 4
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)  # 每个 token 路由给几个专家(top-k)，默认 1
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size",
                                                self.intermediate_size)  # 每个专家 FFN 的中间维，默认同上(2432)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)  # 是否把 top-k 权重归一化成和为1，默认 True
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)  # 负载均衡辅助损失系数 α，默认 5e-4

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)##rsqt是开方取倒数


    #x.float是把精度提升到float32，因为又平方又开方取倒数的对精度要求比较高，type_as是把精度改回来（bfloat16或float16）
    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)

def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    # dim: 每个注意力头的维度 head_dim；end: 预计算到的最大位置数
    # rope_base: RoPE 的底数 base（θ 的底，越大长程衰减越慢）；rope_scaling: YaRN 配置，None 表示不做外推

    # 计算逆频率 θ_i = 1 / base^(2i/dim)，i = 0,1,...,dim/2-1
    # arange(0,dim,2) 得到 [0,2,4,...]（共 dim/2 个），[:dim//2] 是防 dim 为奇数时越界的保护
    # 顺便把 attn_factor 初始化为 1.0（不开 YaRN 时就用这个默认值）
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0

    if rope_scaling is not None:  # 开启 YaRN：对不同频率的维度做不同程度的插值，把短上下文外推到长上下文
        # 从配置字典里取出 YaRN 各项参数（用上一节讲过的 .get(键, 默认值)）
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048),  # 训练时的原始最大长度 L
            rope_scaling.get("factor", 16),                              # 外推倍数 s（如 16 表示想扩到 16 倍）
            rope_scaling.get("beta_fast", 32.0),                         # 高频边界（在 L 内转很多圈的维度）
            rope_scaling.get("beta_slow", 1.0),                          # 低频边界（在 L 内转不到一圈的维度）
            rope_scaling.get("attention_factor", 1.0)                    # YaRN 的注意力温度系数（默认 1.0，不缩放）
        )
        if end / orig_max > 1.0:  # 只有目标长度真的超过原始长度时才需要外推，否则跳过
            # 反函数：给定"在 L 内旋转 b 圈"，解出对应的维度下标 i —— YaRN 用圈数来界定哪些维度算高频/低频
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            # b 越大对应的 i 越小：beta_fast 给出 low（高频侧），beta_slow 给出 high（低频侧），再夹到合法区间
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            # 构造 [0,1] 的线性斜坡：i<=low 处为 0（高频，不动），i>=high 处为 1（低频，全插值），中间线性过渡
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            # 按斜坡混合频率：ramp=0 → 乘 1（频率保留），ramp=1 → 乘 1/factor（频率缩小 = 波长拉长 = 外推）
            freqs = freqs * (1 - ramp + ramp / factor)

    t = torch.arange(end, device=freqs.device)         # 位置序号 m = [0,1,2,...,end-1]
    freqs = torch.outer(t, freqs).float()              # 外积：freqs[m,i] = m * θ_i，即每个位置每个频率的旋转角，形状 [end, dim/2]
    # 把 cos/sin 沿最后一维复制两份后拼接 → [end, dim]，以配合 apply_rotary_pos_emb 里 rotate_half 的"前后半拼接"约定
    # 末尾乘 attn_factor 是 YaRN 的注意力缩放（默认 1.0 时无影响）
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor   #θ0-θ*，θ0-θ*
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin



def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    # 入参形状：q [B,S,H_q,D]，k [B,S,H_kv,D]，cos/sin [S,D]（D=head_dim，已被复制成前后两份）

    # rotate_half：把最后一维(D)从中间切两半，后半段取负搬到前面、前半段搬到后面；输出形状与 x 完全相同
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)

    # cos.unsqueeze(1)：[S,D]→[S,1,D]，插出的"1"落在 head 维上，使所有头共用同一套 cos/sin（广播成 [B,S,H,D]）
    # q*cos + rotate_half(q)*sin：对每一对 (q_i, q_{i+D/2}) 恰好完成一次角度 mθ_i 的二维旋转；.to(q.dtype) 把结果转回 q 原本的 dtype
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)  # 对 k 做同样的旋转
    return q_embed, k_embed   # 返回旋转后的 q、k，形状分别与输入 q、k 相同（只是数值被旋转了）


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen,
                                                                                               num_key_value_heads * n_rep,
                                                                                               head_dim))


class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn


    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        # x: [B, S, 768] 本层输入的隐状态(已被 block 的 input_layernorm 归一化过)
        bsz, seq_len, _ = x.shape                          # 取出 B 和 S，最后一维 768 丢弃

        # 三个线性投影：q_proj 768→768，k_proj/v_proj 768→384(因为 KV 头更少)
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)   # xq:[B,S,768]  xk,xv:[B,S,384]

        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)      # [B,S,768] → [B,S,H,D] 拆成 H 个头
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)   # [B,S,384] → [B,S,Hkv,D] 拆成 Hkv 个头
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)   # [B,S,384] → [B,S,Hkv,D]

        xq, xk = self.q_norm(xq), self.k_norm(xk)          # 对每个头的 D 维做 RMSNorm(QK-Norm，稳定训练)，形状不变

        cos, sin = position_embeddings                     # cos,sin: [Seq, Dim] 当前位置切片出来的 RoPE 表
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)    # 给 q、k 施加旋转位置编码，形状不变；注意 v 不旋转

        if past_key_value is not None:                     # 推理解码时带 KV 缓存
            xk = torch.cat([past_key_value[0], xk], dim=1) # 缓存键[B,P,Hkv,D] 与新键[B,S,Hkv,D] 沿序列维拼 → [B,T,Hkv,D]
            xv = torch.cat([past_key_value[1], xv], dim=1) # 同理拼值 → [B,T,Hkv,D]
        past_kv = (xk, xv) if use_cache else None          # 要缓存就把(已旋转的键, 值)整段存下来给下一步用；否则 None

        # 三件事一次做完：q 转置；k、v 先 repeat_kv 把 Hkv 复制成 H，再转置。转置是把头维提到序列维前面以便做矩阵乘
        xq, xk, xv = (xq.transpose(1, 2),                                  # [B,S,H,D] → [B,H,S,D]
                      repeat_kv(xk, self.n_rep).transpose(1, 2),          # [B,T,Hkv,D]→[B,T,H,D]→[B,H,T,D]
                      repeat_kv(xv, self.n_rep).transpose(1, 2))          # [B,T,Hkv,D]→[B,T,H,D]→[B,H,T,D]

        # 走 flash/SDPA 的条件：支持flash 且 S>1(非单token解码) 且(无缓存的prefill阶段) 且(无padding掩码)
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            # SDPA 内部完成 softmax(QK^T/√D)·V 并自带因果掩码；输入[B,H,S,D]/[B,H,T,D] → 输出[B,H,S,D]
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:                                              # 手写注意力(单token解码、带padding、或没flash 时)
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)   # [B,H,S,D]@[B,H,D,T] → [B,H,S,T] 缩放后的注意力分数
            if self.is_causal:                             # 因果掩码：只对"当前这批"键(最后 S 列)做上三角屏蔽
                scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)  # 加[S,S]的-inf上三角，广播到[B,H,S,S]
            if attention_mask is not None:                 # padding 掩码：mask[B,T] → [B,1,1,T]，给被padding的键位加 -1e9
                scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
            # 在 float32 下对键维做 softmax(稳定)再转回 xq 的 dtype，加 dropout，再乘 V → [B,H,S,T]@[B,H,T,D]=[B,H,S,D]
            output = self.attn_dropout(F.softmax(scores.float(), dim=-1).type_as(xq)) @ xv

        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)   # [B,H,S,D]→[B,S,H,D]→[B,S,768] 把多头拼回
        output = self.resid_dropout(self.o_proj(output))            # 输出投影 768→768，再加残差 dropout → [B,S,768]
        return output, past_kv                             # 返回注意力输出[B,S,768] 和 KV缓存(或 None)



class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MOEFeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        self.act_fn = ACT2FN[config.hidden_act]


    def forward(self, x):
        # x: [B, S, H] 输入隐状态
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)                    # [B,S,H] → [N,H]，把每个token摊平成一行(MoE按token路由，不关心它在哪句哪位)

        # 路由打分：gate 是 Linear(H→E)，给每个token对每个专家算亲和度，softmax成概率分布
        scores = F.softmax(self.gate(x_flat), dim=-1)      # [N,H] → [N,E]，scores[t,e]=token t 去专家 e 的概率

        # 为每个token选概率最高的 k 个专家(k=1)；sorted=False 不给选中的k个排序(略快，反正顺序无所谓)
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        # topk_weight:[N,k] 选中专家的门控权重；topk_idx:[N,k] 选中的是哪几个专家(专家编号)

        # 把top-k权重重归一化到和为1(k=1时恒为1；k>1时因softmax是在全部E上算的、只留k个后权重不再和为1，需重归一)
        if self.config.norm_topk_prob: topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

        y = torch.zeros_like(x_flat)                       # [N,H] 输出累加器，先全0，后面把各token的专家输出加进去

        for i, expert in enumerate(self.experts):          # 遍历每个专家i(只有E=4个)，一次性批量处理所有路由到它的token
            mask = (topk_idx == i)                         # [N,k] 布尔：哪些(token,槽)选了专家i
            if mask.any():                                 # 有token分到专家i才执行(否则跳过昂贵的专家前向)
                token_idx = mask.any(dim=-1).nonzero().flatten()   # [选中数] 路由到专家i的token行号(升序排列) [N,k]-[N,1]-[选中数，1]-[选中数,]
                weight = topk_weight[mask].view(-1, 1)             # [选中数,1] 这些token对专家i的门控权重(与token_idx一一对应)
                # 取这些token → 过专家i的FFN → 乘门控权重 → 按行号加回y的对应行(index_add_=按索引就地累加)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:                            # 训练时若专家i一个token都没分到：
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())  # 防报错

        if self.training and self.config.router_aux_loss_coef > 0:   # 训练时计算负载均衡辅助损失
            # one_hot:[N,k]→[N,k,E]；对N维求均值→[k,E]，得到每个专家实际分到的token比例(负载 f_e)
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            # 辅助损失 = α·E·Σ_e( f_e × P_e )；scores.mean(0):[E] 每个专家的平均路由概率(重要度 P_e)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()  # 非训练时辅助损失置为标量0(同device/dtype)

        return y.view(batch_size, seq_len, hidden_dim)     # [N,H] → [B,S,H] 还原形状返回


class MiniMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value


class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings,
                                                    rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        # input_ids: (batch, seq) 的 token 下标
        batch_size, seq_length = input_ids.shape

        # 兼容拦截：若传进来的是 transformers 新式 Cache 对象(有 .layers)，丢掉，改用本模型自己的 list 缓存
        if hasattr(past_key_values, 'layers'): past_key_values = None
        # 没传缓存就建"每层一个 None"的空缓存；传了就用它。保证它是定长(=层数)的 list
        past_key_values = past_key_values or [None] * len(self.layers)
        # 起始位置 = 已缓存的历史 token 数。past_key_values[0][0] 是第0层的 k，形状 (bsz, 已缓存长度, kv_heads, head_dim)
        # 空缓存(None) → 0，即从头开始；这个值用来给 RoPE 取对应的位置
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0

        # 词嵌入：token 下标 → 向量 (batch, seq, hidden)，再过 dropout
        hidden_states = self.dropout(self.embed_tokens(input_ids))

        # 兜底：freqs_cos/sin 是 persistent=False 的 buffer，新版 transformers 用 meta device 加载时可能变成全 0。
        # 正常 freqs_cos[0,0]=cos(0)=1，若等于 0 说明没初始化好 → 当场重算 RoPE 表并搬到正确的 device
        if self.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.config.head_dim,
                                                        end=self.config.max_position_embeddings,
                                                        rope_base=self.config.rope_theta,
                                                        rope_scaling=self.config.rope_scaling)
            self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)

        # 从预算好的 RoPE 表里切出当前这段 token 对应位置(start_pos ~ start_pos+seq_length)的 cos/sin，
        # 打包传给每一层做旋转位置编码。带缓存时新 token 的位置从 start_pos 开始，不是 0
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length],
                               self.freqs_sin[start_pos:start_pos + seq_length])

        # 逐层前向
        presents = []
        for layer, past_key_value in zip(self.layers, past_key_values):   # 每层配上它自己的缓存槽
            hidden_states, present = layer(
                hidden_states,                    # 当前表示
                position_embeddings,              # RoPE 的 cos/sin
                past_key_value=past_key_value,    # 该层的历史 KV(空时为 None)
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)              # 收集这一层更新后的 KV，供下次解码复用

        hidden_states = self.norm(hidden_states)  # 最后一道 RMSNorm

        # 把所有 MoE 层的负载均衡辅助损失加起来；
        # sum 的第二个参数是初始值(标量 0，dtype/device 对齐)，保证没有 MoE 层时也返回一个 0 而不报错
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)],
                       hidden_states.new_zeros(1).squeeze())

        # 返回：最终表示 / 各层 KV 缓存 / MoE 辅助损失
        return hidden_states, presents, aux_loss




# 继承 PreTrainedModel(给 save/load、from_pretrained、设备管理等) + GenerationMixin(给 .generate() 生成能力)
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig          # 告诉 HF 本模型用哪个 config 类(解析/构建配置时用)
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}  # 声明 lm_head 和词嵌入是同一份权重(共享)

    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()      # 用传入的 config，没传就建一个默认的
        super().__init__(self.config)                 # 调 PreTrainedModel 初始化(注册 config、搭好 nn.Module 框架)
        self.model = MiniMindModel(self.config)        # 核心 Transformer(词嵌入 + N 个 block + 末尾 norm)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)  # 输出头：hidden → 词表大小的 logits
        if self.config.tie_word_embeddings:            # 权重绑定(默认开)：
            self.model.embed_tokens.weight = self.lm_head.weight  # 让输入词嵌入和输出头共用同一份权重(省参数、效果常更好)
        self.post_init()                               # HF 收尾：初始化权重、(重新)绑定 tied 权重等标准步骤

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0,
                labels=None, **kwargs):
        # 跑核心模型，拿到：最终表示 / 更新后的各层 KV 缓存 / MoE 辅助损失
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)

        # logits_to_keep: 只对最后几个位置算 logits(优化)。
        # 是 int 时 → slice(-n, None) 取最后 n 个位置；注意 0 → slice(0,None)=全部(训练用)，1 → 只要最后一个(生成用)
        # 不是 int(比如一组下标张量) → 直接拿它当索引
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        # 取选中位置的表示，过输出头 → (batch, 选中的位置数, vocab) 的 logits
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:                         # 有标签(训练)才算损失
            # 因果 LM 的"错位"：用第 t 位的 logits 去预测第 t+1 位的 token
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()  # x 砍掉最后一位、y 砍掉第一位，对齐
            # 展平成 (N, vocab) vs (N,) 算交叉熵；ignore_index=-100 表示标为 -100 的位置不计入损失(如 padding/prompt)
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)

        # 打包成 HF 标准输出对象(便于配合 Trainer / generate 等)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits,
                                         past_key_values=past_key_values, hidden_states=hidden_states)