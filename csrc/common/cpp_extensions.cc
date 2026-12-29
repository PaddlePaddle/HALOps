// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <torch/extension.h>

#include "kernel/gemm/epilogue_op.h"

namespace halops {

void WriteCacheKVEncoder(
    const torch::Tensor& qkv_input, const torch::Tensor& cu_seq_q,
    const torch::Tensor& cu_seq_k, const torch::Tensor& rotary_embs,
    const torch::Tensor& seq_len_encoder, const torch::Tensor& seq_len_decoder,
    const torch::Tensor& cache_k, const torch::Tensor& cache_v,
    const torch::Tensor& block_tables, const torch::Tensor& q_input,
    const torch::Tensor& k_input, const torch::Tensor& v_input,
    const std::optional<torch::Tensor>& kv_dequant_scale,
    const std::optional<torch::Tensor>& q_norm_gamma,
    const std::optional<torch::Tensor>& k_norm_gamma, const int head_num,
    const int kv_head_num, const int head_dim, const int max_seq_len_q,
    const int max_seq_len_k, const int max_input_len,
    const std::string& cache_quant_type_str);

std::vector<torch::Tensor> WriteCacheKVDecoder(
    const torch::Tensor& qkv_input, const torch::Tensor& cu_seq_q,
    const torch::Tensor& seq_len_encoder, const torch::Tensor& seq_len_decoder,
    const torch::Tensor& rotary_embs, const torch::Tensor& cache_k,
    const torch::Tensor& cache_v, const torch::Tensor& block_tables,
    const std::optional<torch::Tensor>& kv_dequant_scale,
    const std::optional<torch::Tensor>& q_norm_gamma,
    const std::optional<torch::Tensor>& k_norm_gamma, const int head_num,
    const int kv_head_num, const int head_dim, const int max_input_len,
    const std::string& cache_quant_type_str);

std::vector<torch::Tensor> GetQKToken(const torch::Tensor& seq_lens_encoder,
                                      const torch::Tensor& seq_lens_decoder,
                                      const torch::Tensor& cu_seq_q,
                                      const torch::Tensor& cu_seq_k,
                                      const torch::Tensor& actual_cu_seq_k,
                                      const torch::Tensor& seq_lens_kv,
                                      const int kv_head_num);

void EncoderAttention(const torch::Tensor& q_input,
                      const torch::Tensor& k_input,
                      const torch::Tensor& v_input,
                      const torch::Tensor& cu_seq_q,
                      const torch::Tensor& cu_seq_k,
                      const torch::Tensor& attn_out,
                      const std::optional<torch::Tensor>& mask);

void DecoderAttention(
    const torch::Tensor& q_input, const torch::Tensor& cu_seq_q,
    const torch::Tensor& seq_lens_kv, const torch::Tensor& seq_len_encoder,
    const torch::Tensor& seq_len_decoder, const torch::Tensor& cache_k,
    const torch::Tensor& cache_v, const torch::Tensor& block_tables,
    const torch::Tensor& attn_out,
    const std::optional<torch::Tensor>& q_dequant_scale,
    const std::optional<torch::Tensor>& kv_dequant_scale, const int head_num,
    const int kv_head_num, const int head_dim, const int max_seq_k,
    const int mtp_steps, const std::string& cache_quant_type_str);

void DenseGemm(const torch::Tensor& input, const torch::Tensor& weight,
               const std::optional<torch::Tensor>& sfa,
               const std::optional<torch::Tensor>& sfb, torch::Tensor& output,
               const std::optional<torch::Tensor>& bias,
               const std::optional<torch::Tensor>& alpha, const int sm_count,
               const std::string& mode, const bool use_pdl,
               const EpilogueOp epilogue,
               const std::optional<torch::Tensor>& output_sf,
               const double situ_beta,
               const std::optional<double> situ_linear_beta);

void GroupMaskedGemm(const torch::Tensor& input, const torch::Tensor& weight,
                     const std::optional<torch::Tensor>& sfa,
                     const std::optional<torch::Tensor>& sfb,
                     const torch::Tensor& masked_m, torch::Tensor& output,
                     const std::optional<torch::Tensor>& bias,
                     const std::optional<torch::Tensor>& alpha,
                     const int max_m_per_expert, const int sm_count,
                     const std::string& mode);

void GroupContiguousGemm(const torch::Tensor& input,
                         const torch::Tensor& weight,
                         const std::optional<torch::Tensor>& sfa,
                         const std::optional<torch::Tensor>& sfb,
                         const torch::Tensor& expert_ids, torch::Tensor& output,
                         const std::optional<torch::Tensor>& bias,
                         const std::optional<torch::Tensor>& alpha,
                         const int sm_count, const std::string& mode);

void BatchGemm(const torch::Tensor& input, const torch::Tensor& weight,
               const std::optional<torch::Tensor>& sfa,
               const std::optional<torch::Tensor>& sfb, torch::Tensor& output,
               const std::optional<torch::Tensor>& bias,
               const std::optional<torch::Tensor>& alpha, const int sm_count,
               const std::string& mode, const EpilogueOp epilogue,
               const std::optional<torch::Tensor>& output_sf,
               const std::optional<torch::Tensor>& gate, const bool use_pdl);

void LowLatencyMmaGemm(const torch::Tensor& input, const torch::Tensor& weight,
                       const torch::Tensor& sfa, const torch::Tensor& sfb,
                       torch::Tensor& output,
                       const std::optional<torch::Tensor>& input2,
                       const std::optional<torch::Tensor>& weight2,
                       const std::optional<torch::Tensor>& sfa2,
                       const std::optional<torch::Tensor>& sfb2,
                       const std::optional<torch::Tensor>& output2,
                       const int sm_count, const bool use_pdl,
                       const bool use_sigmoid);

std::vector<torch::Tensor> GroupWiseQuant(
    const torch::Tensor& input, const std::string& mode, const bool use_swizzle,
    const bool use_pdl, const std::optional<torch::Tensor>& output_quant,
    const std::optional<torch::Tensor>& output_sf);

std::vector<torch::Tensor> RmsNormQuant(const torch::Tensor& input,
                                        const torch::Tensor& weight,
                                        const double eps,
                                        const bool use_swizzle,
                                        const bool use_pdl);

std::vector<torch::Tensor> VhaPostmixQuant(
    const torch::Tensor& o, const torch::Tensor& mix,
    const torch::Tensor& freqs, const torch::Tensor& positions,
    const int64_t groups, const bool group_major, const bool use_pdl,
    const std::optional<torch::Tensor>& output_quant,
    const std::optional<torch::Tensor>& output_sf, const bool pad_group_rows,
    const std::optional<torch::Tensor>& clear_flags);

std::vector<torch::Tensor> MegaLlMhc(
    const torch::Tensor& x, const torch::Tensor& residual,
    const torch::Tensor& post, const torch::Tensor& comb,
    const torch::Tensor& fn, const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base, const torch::Tensor& norm_weight,
    double rms_eps, double hc_pre_eps, double hc_sinkhorn_eps,
    double hc_post_mult_value, int64_t sinkhorn_repeat, double norm_eps,
    bool mhc_align_fleet, const std::optional<torch::Tensor>& shared,
    bool use_pdl, bool use_swizzle, int64_t token_tiles);
torch::Tensor DecodePairMla(
    const torch::Tensor& q, const torch::Tensor& k_cache,
    const torch::Tensor& indices, const torch::Tensor& lengths,
    const std::optional<torch::Tensor>& attn_sink, const double softmax_scale,
    const int64_t tokens_per_req,
    const std::optional<torch::Tensor>& c128_k_cache,
    const std::optional<torch::Tensor>& c128_indices,
    const std::optional<torch::Tensor>& c128_lengths,
    const std::optional<torch::Tensor>& out, const bool use_pdl,
    const std::optional<torch::Tensor>& swa_k_cache,
    const std::optional<torch::Tensor>& swa_indices,
    const std::optional<torch::Tensor>& swa_lengths, const bool shared_topk,
    const bool shared_swa);

torch::Tensor PrefillPairMla(
    const torch::Tensor& q, const torch::Tensor& swa_k_cache,
    const torch::Tensor& swa_indices, const torch::Tensor& swa_lengths,
    const torch::Tensor& c128_k_cache, const torch::Tensor& c128_indices,
    const torch::Tensor& c128_lengths,
    const std::optional<torch::Tensor>& attn_sink, const double softmax_scale,
    const torch::Tensor& cu_seqlens, const torch::Tensor& cu_pairs,
    const bool use_pdl, const int64_t swa_shift,
    const std::optional<torch::Tensor>& q_positions,
    const std::optional<torch::Tensor>& q_freqs, const double q_norm_eps,
    const std::optional<torch::Tensor>& c128_cu_rows,
    const int64_t c128_total_rows);

std::vector<torch::Tensor> PrefillPairMlaPostmixQuant(
    const torch::Tensor& q, const torch::Tensor& swa_k_cache,
    const torch::Tensor& swa_indices, const torch::Tensor& swa_lengths,
    const torch::Tensor& c128_k_cache, const torch::Tensor& c128_indices,
    const torch::Tensor& c128_lengths,
    const std::optional<torch::Tensor>& attn_sink, const double softmax_scale,
    const torch::Tensor& cu_seqlens, const torch::Tensor& cu_pairs,
    const torch::Tensor& mix, const torch::Tensor& postmix_freqs,
    const torch::Tensor& postmix_positions, const int64_t groups,
    const bool group_major, const bool use_pdl, const int64_t swa_shift,
    const std::optional<torch::Tensor>& q_positions,
    const std::optional<torch::Tensor>& q_freqs, const double q_norm_eps,
    const std::optional<torch::Tensor>& c128_cu_rows,
    const int64_t c128_total_rows);

torch::Tensor DecodeWideSparseMla(
    const torch::Tensor& q, const torch::Tensor& kv_cache,
    const torch::Tensor& lowrank_cache, const torch::Tensor& indices,
    const double softmax_scale,
    const std::optional<torch::Tensor>& topk_lengths,
    const std::optional<torch::Tensor>& attn_sink,
    const std::optional<torch::Tensor>& q_rope,
    const std::optional<torch::Tensor>& out, const bool use_pdl,
    const std::optional<bool>& evict_first, const bool l2_swizzle,
    const int64_t max_ctas);

torch::Tensor PrefillWideSparseMla(
    const torch::Tensor& q, const torch::Tensor& k_c,
    const torch::Tensor& k_lowrank, const torch::Tensor& k_rope,
    const torch::Tensor& indices, const double softmax_scale,
    const std::optional<torch::Tensor>& topk_lengths,
    const std::optional<torch::Tensor>& attn_sink,
    const std::optional<torch::Tensor>& q_rope,
    const std::optional<torch::Tensor>& out, const bool use_pdl,
    const int64_t max_ctas);

torch::Tensor GatherUnpackLowrank128(
    const torch::Tensor& lowrank_buf,
    const std::optional<torch::Tensor>& row_map);

std::vector<torch::Tensor> PrefillPermuteToMaskedGemm(
    const torch::Tensor& x, const torch::Tensor& scale,
    const torch::Tensor& topk_ids, const int num_local_experts,
    const int max_token_num);

std::vector<torch::Tensor> FusedSwigluQuant(
    const torch::Tensor& input, const torch::Tensor& token_nums_per_expert,
    const bool is_fp4);

void MlaAttention(const torch::Tensor& q_or_x, const torch::Tensor& kv_cache,
                  int64_t page_size, const torch::Tensor& positions,
                  const torch::Tensor& freqs_real, double sm_scale,
                  const torch::Tensor& wq_a_weight,
                  const torch::Tensor& q_norm_weight,
                  const torch::Tensor& wq_b_weight, double q_eps,
                  const torch::Tensor& wkv_weight,
                  const torch::Tensor& kv_norm_weight, double kv_eps,
                  const torch::Tensor& swa_loc,
                  const std::optional<torch::Tensor>& attn_sink,
                  const torch::Tensor& wq_a_sf, const torch::Tensor& wq_b_sf,
                  const torch::Tensor& wkv_sf, const torch::Tensor& workspace,
                  const std::optional<torch::Tensor>& wkv_gate_weight,
                  const std::optional<torch::Tensor>& kv_score_ring,
                  const std::optional<torch::Tensor>& kv_gate_ring_row,
                  const std::optional<torch::Tensor>& c128_ape,
                  const std::optional<torch::Tensor>& c128_norm_weight,
                  const std::optional<torch::Tensor>& c128_freqs_real,
                  const std::optional<torch::Tensor>& c128_out_loc,
                  const std::optional<torch::Tensor>& c128_pool,
                  int64_t c128_stride_kv_block, int64_t c128_page_block,
                  const std::optional<torch::Tensor>& c128_page_table,
                  const std::optional<torch::Tensor>& c128_attn_len,
                  int64_t draft_tokens, const torch::Tensor& hidden_states,
                  bool reset_barriers);

torch::Tensor MlaAttentionPlan(
    const torch::Tensor& kv_indices,
    const std::optional<torch::Tensor>& topk_lengths, int64_t page_size,
    int64_t kv_run_step, const std::optional<torch::Tensor>& c128_attn_len,
    const torch::Tensor& workspace);

std::vector<int64_t> MlaWorkspaceBytes(int64_t max_tokens,
                                       const torch::Tensor& wq_a_weight,
                                       const torch::Tensor& wkv_weight,
                                       const torch::Tensor& wo_a_weight,
                                       const torch::Tensor& wo_b_weight);

void CombineWithRopeQuant(const torch::Tensor& q_or_x,
                          const torch::Tensor& positions,
                          const torch::Tensor& freqs_real,
                          const std::optional<torch::Tensor>& attn_sink,
                          const std::optional<torch::Tensor>& c128_attn_len,
                          const torch::Tensor& wo_a_weight,
                          const torch::Tensor& wo_b_weight,
                          const torch::Tensor& workspace);

void MlaOutputProj(const torch::Tensor& wo_a_weight,
                   const torch::Tensor& wo_a_sf,
                   const torch::Tensor& wo_b_weight,
                   const torch::Tensor& wo_b_sf, torch::Tensor& out,
                   const torch::Tensor& workspace);

torch::Tensor GatedOutputProj(
    const torch::Tensor& xq, const torch::Tensor& xsf,
    const torch::Tensor& wo_a_weight, const torch::Tensor& wo_a_sf,
    const torch::Tensor& gate, const torch::Tensor& wo_b_weight,
    const torch::Tensor& wo_b_sf, torch::Tensor& out,
    const torch::Tensor& olora_fp8, const torch::Tensor& olora_sf,
    const torch::Tensor& flags, const bool use_pdl, const bool clear_flags);

void MegaLLMoE(const torch::Tensor& input, const torch::Tensor& router_weight,
               const torch::Tensor& expert_up_weights,
               const torch::Tensor& expert_up_weights_scale,
               const torch::Tensor& expert_down_weights,
               const torch::Tensor& expert_down_weights_scale,
               const torch::Tensor& shared_up_weight,
               const torch::Tensor& shared_up_weight_scale,
               const torch::Tensor& shared_down_weight,
               const torch::Tensor& shared_down_weight_scale,
               const torch::Tensor& latent_down_weight,
               const std::optional<torch::Tensor>& latent_down_weight_scale,
               const torch::Tensor& latent_up_weight,
               const std::optional<torch::Tensor>& latent_up_weight_scale,
               const torch::Tensor& tail_norm_weight,
               const std::optional<torch::Tensor>& correction_bias,
               const std::optional<torch::Tensor>& per_expert_scale,
               const torch::Tensor& tail_epochs,
               const torch::Tensor& tail_uc_bases,
               const torch::Tensor& workspace, const torch::Tensor& tail_out,
               int64_t top_k, int64_t num_router_gates, int64_t tp_rank,
               int64_t tail_mc_base, int64_t tail_grid_cap,
               const std::string& scoring_func, const std::string& activation,
               bool renormalize, double situ_beta, double situ_linear_beta,
               double tail_eps, const std::string& quant_mode, int64_t tp_size,
               bool use_pdl, bool routed_use_swizzle, bool shared_use_swizzle,
               bool latent_use_swizzle);

int64_t MoETailRegionBytes(std::uint32_t capacity, int64_t tp_size,
                           std::uint32_t hidden_size,
                           std::uint32_t latent_size);

int64_t GetWorkspaceSize(std::uint32_t max_tokens, std::uint32_t hidden_size,
                         std::uint32_t intermediate_size,
                         std::uint32_t latent_size, std::uint32_t num_experts,
                         std::uint32_t num_router_gates);

void PrintMoEKernelInfo(const std::string& quant_mode);

std::vector<torch::Tensor> SigmoidGateMulGroupQuant(const torch::Tensor& o,
                                                    const torch::Tensor& gate,
                                                    const bool use_pdl);

std::vector<torch::Tensor> FusedAllReduceMhc(
    const torch::Tensor& x, const torch::Tensor& residual,
    const torch::Tensor& post, const torch::Tensor& comb,
    const torch::Tensor& fn, const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base, const torch::Tensor& norm_weight,
    const double rms_eps, const double hc_pre_eps, const double hc_sinkhorn_eps,
    const double hc_post_mult, const int64_t sinkhorn_repeat,
    const double norm_eps, const bool comb_is_logits, const bool return_logits,
    const std::optional<torch::Tensor>& peer_ptrs,
    const std::optional<torch::Tensor>& counters, const int64_t slot_bytes,
    const int64_t tp_rank, const bool use_pdl);

void MhcSinkhorn(const torch::Tensor& logits, torch::Tensor& out,
                 const double eps, const int64_t repeat,
                 const std::vector<torch::Tensor>& prefetch);

torch::Tensor MhcPostHcMean(const torch::Tensor& x,
                            const torch::Tensor& residual,
                            const torch::Tensor& post,
                            const torch::Tensor& comb, const bool use_pdl);

std::vector<torch::Tensor> FusedHcHead(const torch::Tensor& x,
                                       const torch::Tensor& hc_fn,
                                       const torch::Tensor& hc_scale,
                                       const torch::Tensor& hc_base,
                                       double norm_eps, double hc_eps,
                                       bool return_mean, bool use_pdl);

}  // namespace halops

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#if 0
    m.def("write_cache_kv_encoder", &halops::WriteCacheKVEncoder);
    m.def("write_cache_kv_decoder", &halops::WriteCacheKVDecoder);
    m.def("get_qk_token", &halops::GetQKToken);
    m.def("encoder_attention", &halops::EncoderAttention);
    m.def("decoder_attention", &halops::DecoderAttention);

    py::enum_<halops::EpilogueOp>(m, "EpilogueOp")
        .value("Identity", halops::EpilogueOp::Identity)
        .value("Quant", halops::EpilogueOp::Quant)
        .value("GateMulQuant", halops::EpilogueOp::GateMulQuant)
        .value("Sigmoid", halops::EpilogueOp::Sigmoid)
        .value("SituQuant", halops::EpilogueOp::SituQuant)
        .value("SigmoidGateMulQuant", halops::EpilogueOp::SigmoidGateMulQuant);
    m.def("dense_gemm", &halops::DenseGemm, py::arg("input"), py::arg("weight"),
          py::arg("sfa"), py::arg("sfb"), py::arg("output"), py::arg("bias"),
          py::arg("alpha"), py::arg("sm_count"), py::arg("mode"),
          py::arg("use_pdl") = true,
          py::arg("epilogue") = halops::EpilogueOp::Identity,
          py::arg("output_sf") = py::none(), py::arg("situ_beta"),
          py::arg("situ_linear_beta"));
    m.def("group_masked_gemm", &halops::GroupMaskedGemm);
    m.def("group_contiguous_gemm", &halops::GroupContiguousGemm);
    m.def("batch_gemm", &halops::BatchGemm, py::arg("input"), py::arg("weight"),
          py::arg("sfa"), py::arg("sfb"), py::arg("output"), py::arg("bias"),
          py::arg("alpha"), py::arg("sm_count"), py::arg("mode"),
          py::arg("epilogue") = halops::EpilogueOp::Identity,
          py::arg("output_sf") = py::none(), py::arg("gate") = py::none(),
          py::arg("use_pdl") = true);
    m.def("low_latency_mma_gemm", &halops::LowLatencyMmaGemm, py::arg("input"),
          py::arg("weight"), py::arg("sfa"), py::arg("sfb"), py::arg("output"),
          py::arg("input2"), py::arg("weight2"), py::arg("sfa2"),
          py::arg("sfb2"), py::arg("output2"), py::arg("sm_count"),
          py::arg("use_pdl") = true, py::arg("use_sigmoid") = false);
    m.def("group_wise_quant", &halops::GroupWiseQuant, py::arg("input"),
          py::arg("mode"), py::arg("use_swizzle") = true,
          py::arg("use_pdl") = true, py::arg("output_quant") = py::none(),
          py::arg("output_sf") = py::none());
    m.def("rms_norm_quant", &halops::RmsNormQuant, py::arg("input"),
          py::arg("weight"), py::arg("eps"), py::arg("use_swizzle") = true,
          py::arg("use_pdl") = true);
    m.def("prefill_permute_to_masked_gemm",
          &halops::PrefillPermuteToMaskedGemm);
    m.def("fused_swiglu_quant", &halops::FusedSwigluQuant);

    m.def("mla_workspace_bytes", &halops::MlaWorkspaceBytes);
    m.def("mla_attention_plan", &halops::MlaAttentionPlan);
    m.def("mla_attention", &halops::MlaAttention);
    m.def("combine_with_rope_quant", &halops::CombineWithRopeQuant);
    m.def("mla_output_proj", &halops::MlaOutputProj);
    m.def("gated_output_proj", &halops::GatedOutputProj, py::arg("xq"),
          py::arg("xsf"), py::arg("wo_a_weight"), py::arg("wo_a_sf"),
          py::arg("gate"), py::arg("wo_b_weight"), py::arg("wo_b_sf"),
          py::arg("out"), py::arg("olora_fp8"), py::arg("olora_sf"),
          py::arg("flags"), py::arg("use_pdl") = true,
          py::arg("clear_flags") = false);
    m.def("vha_postmix_quant", &halops::VhaPostmixQuant, py::arg("o"),
          py::arg("mix"), py::arg("freqs"), py::arg("positions"),
          py::arg("groups"), py::arg("group_major") = true,
          py::arg("use_pdl") = true, py::arg("output_quant") = py::none(),
          py::arg("output_sf") = py::none(), py::arg("pad_group_rows") = false,
          py::arg("clear_flags") = py::none());
    m.def(
        "prefill_pair_mla", &halops::PrefillPairMla, py::arg("q"),
        py::arg("swa_k_cache"), py::arg("swa_indices"), py::arg("swa_lengths"),
        py::arg("c128_k_cache"), py::arg("c128_indices"),
        py::arg("c128_lengths"), py::arg("attn_sink"), py::arg("softmax_scale"),
        py::arg("cu_seqlens"), py::arg("cu_pairs"), py::arg("use_pdl") = true,
        py::arg("swa_shift") = 1, py::arg("q_positions") = py::none(),
        py::arg("q_freqs") = py::none(), py::arg("q_norm_eps") = 1e-6,
        py::arg("c128_cu_rows") = py::none(), py::arg("c128_total_rows") = -1);
    m.def("prefill_pair_mla_postmix_quant", &halops::PrefillPairMlaPostmixQuant,
          py::arg("q"), py::arg("swa_k_cache"), py::arg("swa_indices"),
          py::arg("swa_lengths"), py::arg("c128_k_cache"),
          py::arg("c128_indices"), py::arg("c128_lengths"),
          py::arg("attn_sink"), py::arg("softmax_scale"), py::arg("cu_seqlens"),
          py::arg("cu_pairs"), py::arg("mix"), py::arg("postmix_freqs"),
          py::arg("postmix_positions"), py::arg("groups") = 8,
          py::arg("group_major") = true, py::arg("use_pdl") = true,
          py::arg("swa_shift") = 1, py::arg("q_positions") = py::none(),
          py::arg("q_freqs") = py::none(), py::arg("q_norm_eps") = 1e-6,
          py::arg("c128_cu_rows") = py::none(),
          py::arg("c128_total_rows") = -1);
    m.def("decode_pair_mla", &halops::DecodePairMla, py::arg("q"),
          py::arg("k_cache"), py::arg("indices"), py::arg("lengths"),
          py::arg("attn_sink"), py::arg("softmax_scale"),
          py::arg("tokens_per_req"), py::arg("c128_k_cache") = py::none(),
          py::arg("c128_indices") = py::none(),
          py::arg("c128_lengths") = py::none(), py::arg("out") = py::none(),
          py::arg("use_pdl") = true, py::kw_only(),
          py::arg("swa_k_cache") = py::none(),
          py::arg("swa_indices") = py::none(),
          py::arg("swa_lengths") = py::none(), py::arg("shared_topk") = false,
          py::arg("shared_swa") = false);
    m.def("decode_wide_sparse_mla", &halops::DecodeWideSparseMla, py::arg("q"),
          py::arg("kv_cache"), py::arg("lowrank_cache"), py::arg("indices"),
          py::arg("softmax_scale"), py::arg("topk_lengths") = py::none(),
          py::arg("attn_sink") = py::none(), py::arg("q_rope") = py::none(),
          py::arg("out") = py::none(), py::arg("use_pdl") = true, py::kw_only(),
          py::arg("evict_first") = py::none(), py::arg("l2_swizzle") = true,
          py::arg("max_ctas") = 0);
    m.def("prefill_wide_sparse_mla", &halops::PrefillWideSparseMla,
          py::arg("q"), py::arg("k_c"), py::arg("k_lowrank"), py::arg("k_rope"),
          py::arg("indices"), py::arg("softmax_scale"),
          py::arg("topk_lengths") = py::none(),
          py::arg("attn_sink") = py::none(), py::arg("q_rope") = py::none(),
          py::arg("out") = py::none(), py::arg("use_pdl") = true, py::kw_only(),
          py::arg("max_ctas") = 0);
    m.def("gather_unpack_lowrank_128", &halops::GatherUnpackLowrank128,
          py::arg("lowrank_buf"), py::arg("row_map") = py::none());

    m.def("megallmhc", &halops::MegaLlMhc, py::arg("x"), py::arg("residual"),
          py::arg("post"), py::arg("comb"), py::arg("fn"), py::arg("hc_scale"),
          py::arg("hc_base"), py::arg("norm_weight"), py::arg("rms_eps"),
          py::arg("hc_pre_eps"), py::arg("hc_sinkhorn_eps"),
          py::arg("hc_post_mult_value"), py::arg("sinkhorn_repeat"),
          py::arg("norm_eps"), py::arg("mhc_align_fleet") = false,
          py::arg("shared") = py::none(), py::arg("use_pdl") = true,
          py::arg("use_swizzle") = false, py::arg("token_tiles") = 4);

    m.def("mega_ll_moe", &halops::MegaLLMoE);
    m.def("moe_tail_region_bytes", &halops::MoETailRegionBytes,
          py::arg("capacity"), py::arg("tp_size") = 1,
          py::arg("hidden_size") = 4096, py::arg("latent_size") = 2048);
    m.def("moe_get_workspace_size", &halops::GetWorkspaceSize,
          py::arg("max_tokens") = 0, py::arg("hidden_size") = 4096,
          py::arg("intermediate_size") = 512, py::arg("latent_size") = 2048,
          py::arg("num_experts") = 512, py::arg("num_router_gates") = 2);
    m.def("print_moe_kernel_info", &halops::PrintMoEKernelInfo,
          py::arg("quant_mode") = "");

    m.def("sigmoid_gate_mul_group_quant", &halops::SigmoidGateMulGroupQuant);
    m.def("fused_all_reduce_mhc", &halops::FusedAllReduceMhc);
    m.def("mhc_sinkhorn", &halops::MhcSinkhorn);
    m.def("mhc_post_hc_mean", &halops::MhcPostHcMean);
    m.def("fused_hc_head", &halops::FusedHcHead, py::arg("x"), py::arg("hc_fn"),
          py::arg("hc_scale"), py::arg("hc_base"), py::arg("norm_eps") = 1e-6,
          py::arg("hc_eps") = 1e-6, py::arg("return_mean") = false,
          py::arg("use_pdl") = true);
#endif

    py::enum_<halops::EpilogueOp>(m, "EpilogueOp")
        .value("Identity", halops::EpilogueOp::Identity)
        .value("Quant", halops::EpilogueOp::Quant)
        .value("GateMulQuant", halops::EpilogueOp::GateMulQuant)
        .value("Sigmoid", halops::EpilogueOp::Sigmoid)
        .value("SituQuant", halops::EpilogueOp::SituQuant)
        .value("SigmoidGateMulQuant", halops::EpilogueOp::SigmoidGateMulQuant);
    m.def("group_wise_quant", &halops::GroupWiseQuant, py::arg("input"),
          py::arg("mode"), py::arg("use_swizzle") = true,
          py::arg("use_pdl") = true, py::arg("output_quant") = py::none(),
          py::arg("output_sf") = py::none());
    m.def("mega_ll_moe", &halops::MegaLLMoE);
    m.def("moe_tail_region_bytes", &halops::MoETailRegionBytes, py::arg("wide"),
          py::arg("tp_size") = 1, py::arg("hidden_size") = 4096,
          py::arg("latent_size") = 2048);
    m.def("moe_get_workspace_size", &halops::GetWorkspaceSize,
          py::arg("max_tokens") = 0, py::arg("hidden_size") = 4096,
          py::arg("intermediate_size") = 512, py::arg("latent_size") = 2048,
          py::arg("num_experts") = 512, py::arg("num_router_gates") = 2);
    m.def("print_moe_kernel_info", &halops::PrintMoEKernelInfo,
          py::arg("quant_mode") = "");
}
