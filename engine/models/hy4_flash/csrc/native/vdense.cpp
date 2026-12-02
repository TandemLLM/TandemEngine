void hy4_vdense(torch::Tensor x, torch::Tensor t, torch::Tensor suh, torch::Tensor svh, torch::Tensor y, int64_t heads, int64_t per, int64_t off);
void hy4_moe_gud_clamp(torch::Tensor g, torch::Tensor ng, torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv, torch::Tensor xs, torch::Tensor xd, int64_t kbmax, double lim);
void hy4_pair_silu_rot_clamp(torch::Tensor y, torch::Tensor eid, torch::Tensor prow, torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv, torch::Tensor xh, double lim);
void hy4_prefill_gud(torch::Tensor xh, torch::Tensor cnt, torch::Tensor pstart, torch::Tensor iend, torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv, torch::Tensor xd, int64_t items, int64_t kbmax, double lim);
