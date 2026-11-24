void kc_set_pdl(int64_t on);
void kc_pre(torch::Tensor x, torch::Tensor cs, torch::Tensor w, torch::Tensor src, torch::Tensor y, torch::Tensor ab, torch::Tensor alog, torch::Tensor dtb, torch::Tensor g, torch::Tensor beta, double lower, bool beta_bf16, bool shift);
void kc_rows(torch::Tensor qkv, int64_t koff, int64_t voff, torch::Tensor g, torch::Tensor beta, torch::Tensor S, torch::Tensor stk, torch::Tensor ctl, torch::Tensor out, int64_t rep, bool write, c10::optional<torch::Tensor> pre, c10::optional<torch::Tensor> pg, c10::optional<torch::Tensor> pb, c10::optional<torch::Tensor> pn);
