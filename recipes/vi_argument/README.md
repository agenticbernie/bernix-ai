# Recipe: phân loại lập luận tiếng Việt

Recipe cục bộ cho Bernix, **không đổi hợp đồng MCP JSONL `input`/`output`**. Đây là bài phân loại đóng, không phải mô hình phản biện mở. Không có `debate.pdf` trong workspace khi soạn: toàn bộ ví dụ được viết mới, không trích sách/PDF. Không có nhãn A/B/C.

## Rubric và cặp tương phản

Xét phần **“Vậy …”** là kết luận; với câu “X vì Y”, X là kết luận, Y là lý do. Đọc tiền đề đúng như đã cho, không tự thêm khảo sát, nguyên nhân, chứng cứ hoặc chuyên môn. Các từ đánh giá thông thường như “khen trà” thể hiện ý thích trong ngữ cảnh ví dụ, không giả định nói dối/mỉa mai.

| Mã nhãn | Tiêu chí |
| --- | --- |
| `KHAI_QUAT_VOI` | Có quan sát trên một mẫu nhỏ rồi mở rộng thành **mọi thành viên của quần thể lớn hơn**, không có căn cứ đại diện hay quy tắc phổ quát. |
| `PHU_DINH_TIEN_DE` | Đúng dạng: nếu P thì Q; không P; kết luận không Q. Chiều đảo này không được bảo đảm. |
| `LAP_LUAN_VONG_TRON` | Lý do chỉ nhắc lại chính kết luận, không có tiền đề độc lập. |
| `VIEN_DAN_SAI_THAM_QUYEN` | Lý do duy nhất là lời một người thuộc nghề không liên quan, không có bằng chứng/chuyên môn liên quan được nêu. |
| `HOP_LE` | Kết luận được tiền đề bảo đảm, không mở rộng phạm vi. Trong bộ này, giới hạn lại đúng các phần tử đã quan sát: “ba … → cả ba …”. |
| `CHUA_DU_DU_KIEN` | Kết luận chưa được suy ra, **nhưng không có một trong bốn cấu trúc lỗi cụ thể trên**. Không đồng nghĩa với “mọi lập luận sai”. Trong bộ này: nếu P thì Q; không P; vẫn khẳng định Q, không có tiền đề khác bảo đảm Q. |

**Phân biệt khái quát vội / chưa đủ dữ kiện:** “Ba khách khen trà → mọi khách thích trà” là `KHAI_QUAT_VOI`, vì có mẫu → quần thể rõ ràng. “Nếu trà nóng thì cốc ấm; trà không nóng → cốc ấm” là `CHUA_DU_DU_KIEN`, vì thiếu cơ sở cho trường hợp cụ thể, không hề suy từ mẫu sang toàn thể. Nếu có cấu trúc lỗi cụ thể thì chọn mã lỗi đó trước; không dùng mã thiếu dữ kiện như nhãn gom chung. Tương tự, dạng không P → không Q nhận nhãn `PHU_DINH_TIEN_DE`, không nhận nhãn thiếu dữ kiện.

Mỗi tình huống có ba cặp đổi **một chi tiết lập luận**:

1. Đổi phạm vi kết luận “mọi …” ↔ “cả hai/ba …”: khái quát vội ↔ hợp lệ.
2. Đổi phủ định ở kết luận không Q ↔ Q, giữ nguyên nếu P thì Q và không P: phủ định tiền đề ↔ chưa đủ dữ kiện.
3. Đổi lý do từ nhắc lại X ↔ lời người ngoài chuyên môn: vòng tròn ↔ sai thẩm quyền.

Đây là các mẫu tổng hợp có cấu trúc lặp lại, chưa phải bộ đo tiếng Việt ngoài đời được chuyên gia gán nhãn độc lập. Quy ước một nhãn và mức độ đơn giản này là giới hạn của thử nghiệm, không phải phân loại mọi ngụy biện.

## Dữ liệu và khóa test

- `train.jsonl`: 120 dòng, **20 mỗi nhãn**; `test.jsonl`: 30 dòng, **5 mỗi nhãn**.
- `metadata.json`: riêng biệt với JSONL, ánh xạ `id`, `split`, `row` (từ 0), `group_id`, `pair_id`. Có 20 tình huống train / 5 tình huống test; mỗi tình huống 6 dòng và 3 cặp. Không tách cặp hay biến thể cùng tình huống sang split khác.
- Tình huống test mới: thẻ ra vào hết hạn, trụ cầu chịu tải, niêm phong mộ/gốm khảo cổ, giấy tái chế lẫn dầu, ca kiểm thử phần mềm. Không chỉ thay tên người của tình huống train. Cấu trúc suy luận được giữ để đo khả năng chuyển sang tình huống mới.
- `frozen.json`: SHA-256 của cả hai JSONL và metadata, được tạo **trước smoke/train**. Validator, train và compare đều đối chiếu khóa này. Train ghi lại kiểm tra trước khi gọi trainer và đối chiếu sau khi xong; không truyền test cho trainer.
- `build_dataset.py` lưu nguồn tình huống do người soạn viết, chỉ dùng để tái tạo **byte-identical** corpus. **Không chạy lại để đổi khóa hoặc sửa corpus sau khi xem điểm test.** Một thí nghiệm mới cần phiên bản dữ liệu và holdout mới.
- Validator kiểm tra schema, chuỗi không rỗng, đúng 6 nhãn, cân bằng/số lượng, trùng input đã chuẩn hóa Unicode/hoa thường/khoảng trắng trong và giữa split, phủ metadata, cặp đủ hai nhãn khác nhau và group leakage.

Prompt cố định đã nằm trong từng `input`: `Classify reasoning: {lập luận}\nLabel:`. Không thêm prompt/rubric khác khi so sánh. Mã nhãn dài được giữ nguyên, không đổi thành lựa chọn trắc nghiệm.

## Chạy cục bộ, offline

Từ thư mục gốc repo, dùng môi trường đã cài theo README chính. CLI **luôn ép offline và tắt telemetry**, không tự tải weights hay gửi dữ liệu. Cần model/tokenizer `google/flan-t5-small` đúng revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` trong cache. Cold cache là blocker; không tự gọi cloud hoặc đổi revision. Không dùng `critical-thinking/` cũ cho phép so sánh này vì hash dataset không khớp.

```bash
# Chỉ stdlib: không import ML, không tải model
python3 -m unittest tests.test_argument_recipe -v
python3 -m bernix.argument_recipe validate

# Kiểm tra cả tokenizer thật: input lẫn target, tính cả special tokens
.venv/bin/python -m bernix.argument_recipe validate --tokenizer

# Smoke riêng, không xem điểm test và không tiếp tục từ adapter smoke
.venv/bin/python -m bernix.argument_recipe train --steps 2 --output var/vi-argument-smoke

# Train mới từ base; batch 1, CPU FP32, q/v LoRA; default cũng là 120 bước
.venv/bin/python -m bernix.argument_recipe train --steps 120 --output var/vi-argument-120

# Hai model, cùng 30 câu, cùng tokenizer và greedy decoding
.venv/bin/python -m bernix.argument_recipe compare \
  --adapter var/vi-argument-120/adapter --output var/vi-argument-compare
```

Mỗi thư mục output phải **chưa tồn tại** để không ghi đè kết quả. Chọn tên mới nếu chạy lại. Tùy chọn toàn cục `--dataset /đường/dẫn/recipe` đứng **trước** tên lệnh. `train.log`, `validation-before-training.json` và thư mục adapter ở dưới output của train. Giữ `var/` private/ignored; không commit weights hay token. Những lệnh trên không khởi động server, không gọi Dot/Altare, không publish adapter/image.

Trainer tổng quát hiện có được dùng nguyên trạng: seed 42, `r=8`, alpha 16, dropout 0.05, target `q`/`v`, learning rate `5e-5`, batch 1, không gradient accumulation, 120 optimizer steps, không evaluation/checkpoint giữa chừng. Không chọn hyperparameter bằng test và không hứa 120 bước sẽ học được 6 mã nhãn. Chạy smoke và lượt đầy đủ trong process khác nhau; không gặp giới hạn đặt lại interop threads của PyTorch.

### Giới hạn tokenizer

Trainer MCP tổng quát vẫn truncate input/output ở 128 token. Recipe kiểm tra bằng tokenizer thật **trước train** và từ chối bất kỳ dòng nào dài hơn 128, nên không cắt phần lập luận. Compare dùng `truncation=False` sau cùng kiểm tra đó.

Token không bị cắt **không có nghĩa là không mất thông tin**: T5 dùng từ vựng chưa bao phủ hết dấu/chữ tiếng Việt. Validator báo số token `<unk>` và số câu có `<unk>` riêng cho train/test, cả target. Không bỏ dấu hoặc đổi tokenizer để cải thiện điểm trên holdout.

## Chấm điểm không dùng LLM

`compare` nạp base đúng revision; chạy base trước rồi gắn adapter ở chế độ eval. Cùng tokenizer base, tensor đầu vào đã tokenize một lần, CPU, FP32, seed 42, `do_sample=False`, `num_beams=1`, `max_new_tokens=64`, không ràng buộc đầu ra vào danh sách nhãn. Cấu hình decoding đầy đủ và phiên bản thư viện được lưu trong `metrics.json`.

- So **đúng nguyên chuỗi** sau `decode(skip_special_tokens=True)`. Không trích mã nhãn từ văn xuôi, không sửa hoa/thường hay trim để cứu đáp án. Ngoài 6 mã = sai, vẫn giữ trong mẫu số; tính false negative cho nhãn đúng.
- Số câu đúng, accuracy, macro-F1 trung bình **đủ 6 nhãn**, cùng TP/FP/FN/F1 từng nhãn.
- `pairs_both_correct` / `pairs_total`: chỉ tính đúng cặp nếu **cả hai** vế đúng; ở test có 15 cặp.
- `hop_le_as_fallacy`: số câu đúng là `HOP_LE` nhưng bị gán một trong bốn mã lỗi. `hop_le_as_insufficient` và `hop_le_wrong_total` báo riêng, tránh che nhầm lẫn với thiếu dữ kiện hoặc đầu ra vô hiệu.
- `predictions.jsonl`: từng câu có ID, group, pair, prompt nguyên gốc, gold, raw prediction và đúng/sai của **cả base và adapter**.
- `metrics.json`: hash dataset, hash safetensors adapter, manifest train, cấu hình, token audit và các điểm trên. Compare từ chối adapter sai base/revision/train-hash hoặc không phải q/v LoRA.

Nếu ngang hoặc kém: báo các lỗi nổi bật và **dừng trước mọi chỉnh sửa dựa trên test**. Nếu điểm cao hơn cũng chỉ là kết quả trên 30 ví dụ tổng hợp, không chứng minh chất lượng phản biện mở. Xem [kết quả đo thật](../../reports/VI_ARGUMENT_RESULTS.md).

## Dùng từ Dot: prepare → người dùng duyệt → start

Đây là hướng dẫn sử dụng, **không phải ủy quyền gửi dữ liệu hoặc chạy cloud từ phiên làm việc này**. Chỉ thực hiện khi người dùng muốn chạy trên dịch vụ riêng đã cấu hình:

1. Kiểm tra local với `validate --tokenizer`. Đưa **nội dung đầy đủ** `train.jsonl` cho Dot qua kênh riêng đã được người dùng chấp thuận. Không gửi test/metadata/frozen; không truyền URL, đường dẫn máy local, PDF hay file ID cho backend. Không chuyển nhãn thành A/B/C, không diễn đạt lại input/output.
2. Dot gọi `prepare_dataset(jsonl=<toàn bộ 120 dòng input/output>, max_steps=120)`. API vẫn dùng dữ liệu text → text tổng quát, không có trường nhãn/group chuyên biệt.
3. Dot hiển thị **tất cả 120 ví dụ trả về**, `preview_id`, `revision`, `max_steps=120`, giới hạn 128 token và cảnh báo `<unk>`/chưa có bằng chứng cải thiện. Yêu cầu người dùng duyệt chính xác revision đó. Việc yêu cầu chuẩn bị hoặc đọc recipe **không phải duyệt train**.
4. **Chỉ sau người dùng duyệt rõ ràng**: `start_training(preview_id=<ID trả về>, revision=<revision vừa duyệt>, approved=true)`. Preview hết hạn thì prepare lại và duyệt revision mới. Không đưa owner giả vào request, không thay OAuth/owner checks/allowlist/storage/ZIP.
5. Theo dõi `get_job`, dùng `cancel_job` khi được yêu cầu; khi xong lấy link ZIP private/hết hạn bằng `get_artifact`. Không public adapter. Sau khi tải ZIP được phép và giải nén an toàn vào thư mục mới, dùng `compare --adapter <thư mục adapter> --output <thư mục mới>` với corpus đã khóa ở local. Manifest phải có đúng hash train và base revision. Không gọi thêm train để tối ưu theo điểm holdout.
