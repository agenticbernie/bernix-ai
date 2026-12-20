# Kết quả thật: recipe lập luận tiếng Việt

Đo cục bộ ngày 2026-12-21, offline. Không gọi Dot/Altare, không push, không publish image/adapter, không redeploy và không chạy job cloud. Đây là thử nghiệm phân loại sáu mã nhãn, không phải đánh giá câu phản biện mở.

## Dữ liệu khóa trước train

- 120 train (20/nhãn), 30 test (5/nhãn); 20/5 tình huống tách biệt và 60/15 cặp. `group_id`/`pair_id` nằm trong metadata riêng, không truyền cho model.
- Tất cả ví dụ do người soạn viết mới, không tìm thấy/không đọc `debate.pdf`, không chép sách.
- Train SHA-256: `2350341cb7d9b84ace14a56de0f583adb130862703039b88901f4f94ce37a8a6`.
- Test SHA-256: `8cc5c0d7e1f095cc52a3eea46d7c7490306087dbf402facad87715a3c2f2e0ef`.
- Metadata SHA-256: `6dd9860dd0f67e2ec362fc9df20eca5edabfd0a7abcb9f7e54a773fcbf1bcf0a`.
- [Khóa dataset](../recipes/vi_argument/frozen.json) được tạo trước smoke. Train lưu [validation trước optimizer](vi_argument_120/validation-before-training.json), kiểm tra lại sau train. Không truyền test cho trainer, không chọn checkpoint bằng test.

### Tokenizer thật

Cùng tokenizer `google/flan-t5-small`, revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`, tính cả special tokens:

| Kiểm tra | Train | Test |
| --- | ---: | ---: |
| Dài nhất input | 67 | 72 |
| Dài nhất target | 16 | 16 |
| Mẫu bị cắt ở 128 token | 0 | 0 |
| Input có `<unk>` | 120/120 | 30/30 |
| Tổng `<unk>` ở input | 893 | 286 |
| Tổng `<unk>` ở target | 0 | 0 |

Audit bổ sung cho thấy 150 input có 150 chuỗi token khác nhau, không có va chạm toàn chuỗi sau tokenize. Tuy nhiên, **không truncate không có nghĩa là bảo toàn tiếng Việt**: `<unk>` làm mất nhiều chữ/dấu, là hạn chế nghiêm trọng của tokenizer này. Không đổi tokenizer, bỏ dấu hay sửa prompt theo kết quả test.

## Thực thi train

Dùng trainer tổng quát hiện có, không sửa OAuth/owner/approval/allowlist/storage/ZIP hoặc trainer:

- Base FLAN-T5-small revision trên, 76.961.152 tham số; LoRA q/v `r=8`, alpha 16, dropout 0,05; 344.064 tham số trainable.
- CPU FP32, batch 1, learning rate `5e-5`, seed 42. Không dùng adapter cũ trong `critical-thinking/`.
- [Smoke](vi_argument_120/smoke-manifest.json): **2 bước**, loss 5,971861; thời gian trong manifest 3,283 giây; peak process RSS 801.718.272 byte. Nạp lại bằng process `bernix.infer` riêng thành công trên prompt train-style; đầu ra lạc đề. Không chấm test ở smoke.
- [Lượt đầy đủ](vi_argument_120/training-manifest.json): **120/120 bước**, một epoch, loss trung bình **5,9032215635**; thời gian trong manifest **49,124 giây**; peak process RSS **834.654.208 byte (~796 MiB)**. Đây là số đo process trainer, không phải tổng RAM cả máy hay quota cloud.
- Không lỗi finite-loss/cancel, không có blocker cho lượt train đầy đủ. Loss không được dùng như bằng chứng chất lượng.

Weights và log đầy đủ giữ local/ignored tại `var/vi-argument-smoke/` và `var/vi-argument-120/`. Không commit/public weights.

## So sánh held-out

Cùng 30 input, cùng tokenizer/tensor đầu vào, base chạy trước rồi gắn adapter và eval. Greedy không sampling, một beam, `max_new_tokens=64`, không constrained decoding. Nhãn sai định dạng không được sửa hay loại khỏi mẫu số. Không dùng LLM chấm điểm.

| Chỉ số | Base | Adapter 120 bước |
| --- | ---: | ---: |
| Câu đúng | **0/30** | **0/30** |
| Accuracy | 0 | 0 |
| Macro-F1 (đủ 6 nhãn) | **0,0000** | **0,0000** |
| Cặp có cả hai vế đúng | **0/15** | **0/15** |
| Đầu ra ngoài 6 mã nhãn | **30/30** | **30/30** |
| `HOP_LE` bị gán một trong 4 mã lỗi | 0/5 | 0/5 |
| `HOP_LE` bị gán `CHUA_DU_DU_KIEN` | 0/5 | 0/5 |
| `HOP_LE` sai tổng cộng, kể cả output vô hiệu | **5/5** | **5/5** |

**Không được diễn giải 0 ca “gán mã lỗi” là phân biệt tốt HOP_LE:** cả hai model không trả về bất kỳ mã nhãn hợp lệ nào, kể cả HOP_LE. Mỗi nhãn có TP=0, FN=5, F1=0; FP vào các nhãn đã định nghĩa bằng 0 vì tất cả output ở ngoài tập nhãn.

- 13/30 raw output đổi khi gắn adapter; **0** câu chỉ adapter đúng và **0** câu chỉ base đúng.
- Lỗi nổi bật là **không tuân thủ đầu ra mã nhãn**, văn xuôi lạc đề/lặp lại; do đó không thể suy ra một ma trận nhầm lẫn hữu ích giữa các loại lập luận từ lượt này.
- Ví dụ `bridge-3` (`PHU_DINH_TIEN_DE`): cả hai trả `The rung is a rung of a rung. ...`, không phải mã nhãn.
- Ví dụ `bridge-2` (`HOP_LE`): base trả `The number of cu o u có vt nt. ...`; adapter cũng trả văn xuôi `The number of tr cu o u có vt nt. ...`. Cả hai sai.
- Token `<unk>`, số bước và thiết lập hiện tại là các hạn chế được ghi nhận; thí nghiệm này **không xác lập nguyên nhân** lỗi bằng ablation.

**Kết luận: không có bằng chứng adapter tốt hơn base. Dừng tại đây, không chỉnh dữ liệu/prompt/hyperparameter theo tập test này.** Không biến việc train/reload thành tuyên bố cải thiện, và không suy rộng ra năng lực phản biện mở.

Bằng chứng máy đọc:

- [Từng câu: gold, raw base/adapter và đúng/sai](vi_argument_120/predictions.jsonl).
- [Metrics đầy đủ, từng nhãn, adapter hash, decoding config, phiên bản thư viện](vi_argument_120/metrics.json).
- [Rubric, dữ liệu và lệnh chạy lại](../recipes/vi_argument/README.md).

**Chạy lại compare, không đổi model/dữ liệu/cấu hình:** cả `metrics.json` và `predictions.jsonl` giống nhau **từng byte** giữa hai lượt. [Hash kiểm chứng](vi_argument_120/repeatability.json). Đây là kiểm chứng lặp lại inference trong môi trường này, không phải lặp lại train hoặc bảo đảm giống trên mọi phiên bản thư viện.

Môi trường đo: torch `2.16.0+cpu`, transformers `4.57.6`, peft `0.22.0`, tokenizers `0.22.2`, datasets `4.8.5`. Có FutureWarning từ PEFT về transformers < 5.6; không đổi dependency/model trong thí nghiệm này.

## Lệnh đã chạy

Từ gốc repo (các thư mục output lúc chạy chưa tồn tại):

```bash
.venv/bin/python recipes/vi_argument/build_dataset.py
.venv/bin/python -m bernix.argument_recipe validate --tokenizer
python3 -m unittest tests.test_argument_recipe -v
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
.venv/bin/python -m bernix.argument_recipe train --steps 2 --output var/vi-argument-smoke
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  .venv/bin/python -m bernix.infer var/vi-argument-smoke/adapter \
  'Classify reasoning: Ba khách khen trà. Vậy cả ba khách ấy thích trà.
Label:'
.venv/bin/python -m bernix.argument_recipe train --steps 120 --output var/vi-argument-120
.venv/bin/python -m bernix.argument_recipe compare \
  --adapter var/vi-argument-120/adapter --output var/vi-argument-compare
.venv/bin/python -m bernix.argument_recipe compare \
  --adapter var/vi-argument-120/adapter --output var/vi-argument-compare-repeat
.venv/bin/python -m compileall -q bernix/argument_recipe.py recipes/vi_argument/build_dataset.py tests/test_argument_recipe.py
git diff --check
```

Kết quả kiểm thử cuối: **25/25** test recipe bằng `python3` (stdlib, không cần model), **34/34** test trong unit suite hiện có; compileall và `git diff --check` đều qua. Không chạy formatter/linter (lệnh kiểm tra tool offline bị chặn); không coi compileall là lint.

Không chạy lại `build_dataset.py` để thay khóa sau khi chấm. Để chạy lại train/compare, chọn thư mục output mới và giữ nguyên corpus.

## Chưa xác minh / giới hạn

- Không chạy workflow recipe thật từ Dot hoặc job Altare: cần người dùng duyệt riêng. Không kiểm tra lại live OAuth, deploy/container acceptance hay ZIP cloud trong lượt này; các phần đó không bị đổi.
- Cold-cache không được tự download: lệnh model sẽ thất bại rõ ràng nếu thiếu revision/cache. Lượt này dùng cache có sẵn.
- Dữ liệu tổng hợp nhỏ, cấu trúc lặp; chưa được người gán nhãn độc lập thẩm định; không có suy luận thống kê rằng kết quả đại diện tiếng Việt tự nhiên.
- Không quét/lưu token, không public adapter. Thư mục `critical-thinking/` đã tồn tại, không bị sửa hoặc dùng làm adapter của phép đo này.
