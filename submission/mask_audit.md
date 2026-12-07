# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Trên dòng mẫu `A-0002` (quyết định 3/4), chỉ có 37 trên tổng số 1,194 token (chiếm 3.1%) được tính loss, nằm gọn trong khối `<tool_call>...</tool_call><|im_end|>` ở lượt assistant cuối cùng; toàn bộ system prompt, luật vận hành, các lượt gọi tool trước đó, thẻ `<tool_response>` và cặp thẻ `<think>` rỗng đều được gán nhãn `-100` để bỏ qua. Phần `<tool_response>` bắt buộc phải loại khỏi loss vì đây là phản hồi thật từ cơ sở dữ liệu chứ không phải đầu ra của model; nếu cho tính loss lên nó, model sẽ học thuộc cách tự bịa ra dữ liệu trả về thay vì chờ tool thực thi. Khi chuyển sang mode `everything`, toàn bộ 1,194/1,194 token (100%) đều mang loss nên model phải học lại cả prompt hệ thống lẫn observation từ môi trường, làm loãng tín hiệu ở quyết định chính. Ngoài ra, việc tách mỗi quyết định thành một dòng riêng giữ cho prompt lúc inference trùng khớp hoàn toàn với prefix lúc train (`True`), tránh lệch template `<think>` của Qwen3 ở các lượt giữa hội thoại (vốn chỉ đạt 1/4 lượt khớp nếu gộp cả trajectory vào một dòng).
