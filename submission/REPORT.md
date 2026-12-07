# LAB 21 · Báo cáo (1 trang)

Nhóm: Lê Quý Toàn (cá nhân, MSSV 2A202603941) · Máy: Colab Pro T4 GPU (Tesla T4 15,360 MiB, fp16) · Adapter: live do mình tự train (`adapters/n21-lora`)
Đường: LogiX (mặc định) · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3B-Track3-Day21-LeQuyToan-2A202603941-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/1V9HLCqUzCJYLTgc8CxZuODX6rjdj5Int?usp=sharing · Công cụ AI đã dùng: Trợ lý AI hỗ trợ viết script chạy thêm (`steps/bonus_experiments.py`, notebook Colab), gỡ lỗi `LD_LIBRARY_PATH` CUDA 12 cho `llama-server` trên Colab và kiểm tra cấu trúc báo cáo; toàn bộ lần chạy và số liệu trong bảng đều được lấy trực tiếp từ `results/`.

## 1 · Mask audit
Trên mẫu `A-0002` (quyết định 3/4), loss chỉ tính trên 37/1,194 token (3.1%) thuộc khối `<tool_call>...</tool_call><|im_end|>` cuối cùng, còn system prompt, lịch sử hội thoại trước đó, `<think>` rỗng và toàn bộ `<tool_response>` đều được gán nhãn `-100`. Nếu để `<tool_response>` mang loss (như ở mode `everything`, 1,194/1,194 token = 100%), model sẽ học cách tự bịa output của tool thay vì chờ môi trường thực thi. Đồng thời tách mỗi bước quyết định thành một dòng giữ cho prompt khi inference luôn là prefix của chuỗi training (`eval prompt is a prefix = True`).

## 2 · Train
Config: `r = 16`, `alpha = 32`, `target_modules = all-linear`, `lr = 2e-4`, `1 epoch`, `effective_batch = 8`, `max_length = 1536`, tách theo `task_id` (`assert_no_leak` đảm bảo không lọt dev) · rows: 1,040 dòng (từ 1,058 trajectory $\to$ 782 PASS $\to$ 727 sau dedupe, chiếm 3.08% token mang loss = 34,400/1,118,648 token; 10,092,544/606,142,464 tham số train = 1.67%) · thời gian: 11.2 phút (`671.7s`, 130 steps, smoke run 32 dòng mất `28.16s`).
Training loss giảm đều từ `0.6447` (step 5) xuống `0.0039` ở step 130 (`train_loss` trung bình `0.0573`), nhưng loss thấp chỉ cho thấy model khớp chuỗi token trên tập train nên không thể thay cho kết quả thực thi trên dev ở Bước 3.

## 3 · Base vs adapted trên cùng 60 dev task IDs (k = 3)

| | prompt | pass^k | pass^1 | format | tokens / solved |
|---|---|---:|---:|---:|---:|
| base (`base-tool-zero`) | zero | 0.07 (0.0667) | 0.11 | 1.00 | 15,714 |
| base (prompt tốt nhất: `base-tool-few`) | few | 0.25 (0.2500) | 0.28 | 1.00 | 14,207 |
| adapted (`adapted-tool-zero`) | zero | 0.97 (0.9667) | 0.98 | 1.00 | 3,459 |
| regression: contract còn lại (`sql`) | base `few` → adapted `few` | 0.17 → 0.18 (0.1667 → 0.1833) | 0.28 → 0.29 | 0.67 → 0.92 | 1,816 → 1,732 |

Kết luận: LoRA SFT thắng áp đảo prompt mạnh nhất của model gốc (`base-tool-few`) trên contract `tool`, kéo `pass^k` từ `0.25` lên `0.97` (`0.9667`) và giảm lượng token tiêu tốn cho mỗi task giải được hơn 4 lần (`14,207` xuống `3,459`, do không cần nhồi 4 ví dụ dài vào system prompt và ít phải lặp lượt lỗi). Trên contract không train (`sql`, dùng chung prompt `few`), `adapted-sql-few` không bị tụt điểm (`delta = +0.0166`), thậm chí tỷ lệ tuân thủ đúng một khối SQL tăng từ `0.67` lên `0.92` vì adapter học được kỷ luật giữ format chặt hơn. (Lưu ý: lúc thử cờ tùy chọn `--many` của base bị OOM ở lượt 150/180 trên T4 14.56 GiB VRAM nên bảng so sánh chính giữ `zero` và `few` như yêu cầu chuẩn.)

## 4 · Export (30 dev task đầu, k = 3, `llama-server` build `b12977` với CUDA 12)
| file | MB | pass^k | pass^1 | format |
|---|---:|---:|---:|---:|
| trước export (HF, cùng 30 task) | — | 0.97 (0.9667) | 0.9889 | 1.00 |
| `n21-f16.gguf` | 1198.2 | 0.9333 | 0.9778 | 1.00 |
| `n21-Q8_0.gguf` | 639.4 | 0.9333 | 0.9778 | 1.00 |
| `n21-Q4_K_M.gguf` | 396.7 | 0.8333 | 0.8778 | 1.00 |

Chat template nằm sẵn trong GGUF (`template_in_gguf = true`, 4,168 ký tự). Chuyển sang `n21-f16.gguf` và `n21-Q8_0.gguf` chỉ giảm nhẹ `pass^k` từ `0.9667` xuống `0.9333` (Q8_0 giảm gần một nửa dung lượng nhưng giữ nguyên điểm so với f16), còn `Q4_K_M` giảm xuống `0.8333` chủ yếu do vài lỗi chọn nhầm loại xe (`sai loại xe: truck, cần van`). Khi dựng `llama-server` trên Colab, mình phải thêm đường dẫn thư viện CUDA 12 của wheel Python vào `LD_LIBRARY_PATH` vì CUDA 13 mặc định trên VM làm `libggml-cuda.so` rơi về CPU.

## 5 · Thí nghiệm Bonus (+10) và điều chúng tôi chưa chắc

- **Bỏ `enable_thinking=false` khi export (`--no-template-kwargs`, `results/bonus-export-nothink.json`, +2đ):** Chạy lại `n21-Q4_K_M.gguf` mà không gửi tham số tắt thinking khiến `pass^k` tụt mạnh từ `0.8333` xuống còn **`0.20`** (`pass^1 = 0.3556`, `format = 0.9062`, `5,457` tok/solved), với 41 lượt lỗi `"không có câu trả lời cuối"` do Qwen3 bật suy luận `<think>` đốt hết 160 token giới hạn trước khi kịp trả lời hoặc gọi tool.
- **`--target q_proj,v_proj` vs `all-linear` ở cỡ tham số tương đương (`results/bonus-qv-tool-zero.json`, +3đ):** Ghép `r = 72, alpha = 144` cho `q_proj,v_proj` cho `10,321,920` tham số train (tương đương `10,092,544` của `all-linear r=16`), train 10.0 phút (`602.7s`), đạt `pass^k = 0.9167` (`pass^1 = 0.95`, `3,496` tok/solved), thấp hơn 5 điểm phần trăm so với `all-linear` (`0.9667`). Điều này khớp với nhận định của bài "LoRA Without Regret": đặt LoRA lên cả các lớp MLP giúp điều chỉnh hành vi gọi tool tốt hơn chỉ dồn rank lớn vào `q_proj,v_proj`.
- **Train cả hai contract (`--contracts tool sql`, `results/bonus-both-*.json`, +5đ):** Train trên 1,407 dòng (`3.76%` token mang loss, `912.4s`) đẩy `sql` zero-shot từ base `0.1667` (`sql few`) lên **`0.85`** (`pass^1 = 0.9222`, `format = 1.00`, `315` tok/solved), nhưng làm `tool zero` giảm từ `0.9667` xuống **`0.8667`** do cùng rank `r=16` phải gánh hai định dạng đầu ra khác nhau; riêng `sql few` đạt `0.7667` (`641` tok/solved), thấp hơn `sql zero` vì ví dụ few-shot làm prompt dài hơn và hơi xung đột với khuôn mẫu đã học. Khi train hết cả hai contract, LogiX không còn contract nào đứng ngoài làm bài kiểm tra regression, nên thực tế phải thay bằng một benchmark độc lập ngoài hệ LogiX (ví dụ bài đọc-hiểu/QA tiếng Việt hoặc bộ text-to-SQL khác domain).

**Điều chúng tôi chưa chắc:** Toàn bộ thử nghiệm mới chạy trên một seed (`seed=21`), tập dev nhỏ (60 task cho CP3 và lát cắt 30 task cho CP4) với `k=3` và nhiệt độ `0.7`; khi chạy `Qwen3-0.6B` bằng `fp16` (train) và `fp32` (eval) trên T4 có thể cho sai số nhỏ nếu đổi sang `bf16` trên GPU Ampere trở lên hoặc sang kiến trúc máy khác khi chạy `llama.cpp`.
