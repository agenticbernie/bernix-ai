# Kết quả recipe bàn giao tiếng Anh — 2026-12-21

**Đã chạy model thật, nhưng chưa đủ bằng chứng để nâng recipe thành mặc định hay ứng viên dùng thật.** Adapter được chọn trên dev đạt **14/40** câu đúng đủ ba trường theo rubric canonical đã khóa, so với **0/40** của base. Có tín hiệu học tác vụ, nhưng chất lượng còn thấp, phụ thuộc cách diễn đạt và scorer bỏ sót các paraphrase đúng nghĩa. Đây là dữ liệu tổng hợp, không phải production accuracy.

Không đổi mặc định MCP, auth/owner/approval, queue/cancel/timeout, ZIP hay Dot. Không commit, push, publish, redeploy hoặc chạy cloud. Weights/log đầy đủ nằm local trong `var/handoff-evaluation/`; bằng chứng bên dưới chỉ chứa dữ liệu tổng hợp và số đo.

## Giao thức và lựa chọn trước test

- Giữ `google/flan-t5-small`, revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`. CPU FP32; q/v LoRA r=8, alpha=16, dropout=0,05; batch=1; seed=42; 344.064 tham số trainable trên base 76.961.152 tham số.
- 160 train / 40 dev / 40 test; 80/20/20 nhóm, hai paraphrase mỗi nhóm; 16 họ template tách split. Bốn loại tình huống cân bằng: thông thường, đổi người, đổi hạn, không có hạn. Gold owner/action/deadline nằm trong metadata riêng. Không truyền dev/test vào trainer.
- [Dữ liệu, hash và tiêu chí khóa](../recipes/handoff/frozen.json), [validation trước optimizer](handoff/validation-before-training.json). Train hash `61a4369f5d4cfc3ca4b68ef301d18a4b3713428945cf2413a182789b9d170995`; test hash `7cd1d113fd43224dafd4f98147732081446c318c7e5a68a5ce6a5b5e532a6a26`.
- Cùng prompt, tokenizer và tensor input cho base/adapter; greedy, một beam, `max_new_tokens=64`; không constrained decoding. Token dài nhất input: **98/94/93**, target: **18/17/18**; không truncation, không `<unk>` ở cả ba split.
- Lượt đầu 300 bước, learning rate `5e-5`: dev base **0/40**, adapter **0/40**. Chỉ sau kết quả này mới thử đúng một thay đổi đã đăng ký: learning rate `5e-4`, vẫn 300 bước, train lại từ base. Lý do: thử tăng cường độ cập nhật, không tăng bước để che lỗi smoke.
- Lượt thứ hai đạt dev **17/40**, base **0/40**. [Selection](handoff/selection.json) khóa hash adapter trước [lần mở test duy nhất](handoff/test-opened.json). Không đổi dữ liệu, prompt, nhãn, tiêu chí canonical hoặc chọn lại model sau test. Không sweep thêm.

## Test đã khóa: kết quả sau kiểm tra lỗi scorer

| Chỉ số canonical | Base | Adapter `5e-4`, 300 bước |
| --- | ---: | ---: |
| Đúng người | 4/40 | 31/40 |
| Đúng việc | 2/40 | 28/40 |
| Đúng hạn / biểu đạt không có hạn đúng dạng | 1/40 | 15/40 |
| **Đúng đủ ba trường** | **0/40 (0%)** | **14/40 (35%)** |
| Không chấm chắc theo grammar / deadline unknown | 35/40 | 7/40 |
| Bịa ngày/giờ hạn cụ thể khi gold không có hạn, sau audit toàn bộ 10 mẫu | 0/10 | 0/10 |

**0/40 không có nghĩa base không tạo được câu đúng nghĩa nào.** Rubric bảo thủ chỉ nhận dạng câu canonical, không phải bộ chấm ngữ nghĩa tổng quát. Câu đúng có “no later than” thay vì “by”, hoặc thêm “now”, vẫn bị đánh sai; adapter có thể hưởng lợi từ học định dạng. Không đổi rubric để cứu những câu đó sau test. ROUGE không được tính hay dùng làm tiêu chí.

Chẩn đoán bổ sung, **không dùng để chọn model**: adapter đúng 5/10 mẫu thông thường, 4/10 đổi người, 5/10 đổi hạn và 0/10 không có hạn theo grammar. Cả hai đều **0/20 nhóm có cả hai paraphrase cùng đúng canonical**. Điều này cho thấy độ nhạy với template; không suy ra mọi cặp đều sai ngữ nghĩa. Xem [audit số điểm và nhóm](handoff/scoring-audit.json).

### Lỗi scorer được phát hiện và công khai

Scorer ban đầu gắn `invented_deadline=true` cho mọi nhánh `by ...` trên gold-null. Nó đếm nhầm **8 câu test** có “by no deadline specified” / “by no scheduled deadline specified” là bịa hạn. Những câu này **không hề bịa ngày/giờ**; chúng sai dạng canonical. Một ca dev cũng mắc lỗi đếm này.

Đã sửa implementation để phân biệt phủ định deadline với ngày/giờ cụ thể, và đánh dấu cụm hạn không nhận dạng được là unknown. Điều này thực thi tiêu chí đã khóa (“specific date/time”), **không đổi tiêu chí đúng canonical**. Thêm regression tests. Không train/infer lại và không lựa chọn lại model. Lệnh `rescore` chỉ chấm lại các prediction đã lưu vào thư mục mới:

- [Kết quả test gốc, giữ nguyên kể cả cờ lỗi](handoff/original/test/metrics.json), [prediction gốc](handoff/original/test/predictions.jsonl).
- [Kết quả sửa lỗi](handoff/corrected/test/metrics.json), [prediction + điểm từng trường](handoff/corrected/test/predictions.jsonl).
- Các file sửa lỗi ghi SHA-256 của kết quả gốc và scorer mới. Audit xác nhận raw predictions và **tất cả điểm owner/action/deadline/all_three không thay đổi** trên dev và test. Thứ tự chọn adapter cũng không thay đổi.
- [Audit cả 20 đầu ra thuộc 10 mẫu không có deadline](handoff/deadline-audit.json): không có ngày/giờ bịa ở cả hai model; không còn trường hợp chưa phân xử về câu hỏi hẹp này. Đây là kiểm tra định tính của assistant, không phải gán nhãn độc lập bởi con người. Các unknown khác vẫn giữ nguyên.

Vì có sửa lỗi implementation sau khi mở test, đây không phải một phép đo hoàn toàn nguyên vẹn từ đầu đến cuối. Không che sự kiện này, không diễn giải 8 false-positive ban đầu thành lỗi hallucination thật, và không dùng lần chấm lại làm lý do nâng mặc định.

## Ví dụ để tự kiểm tra

- **Cải thiện nội dung thật**, `handoff-test-0006`: gold Colin / publish the demo script / Sunday, February 22, 2026. Base: “Luca will publish the demo script by Monday, February 23, 2026.” Adapter: “Colin will publish the demo script by Sunday, February 22, 2026.”
- **Giữ người cũ sai**, `0011`: gold Sam, nhưng adapter: “Hugo will test the API credentials by Thursday, June 18, 2026.”
- **Giữ hạn cũ sai**, `0023`: hạn cuối Friday, September 18, 2026, nhưng adapter: “Victor will prepare the contract register by Tuesday, August 18, 2026.”
- **Mâu thuẫn trong một câu**, `0014`: adapter trả “Grace will update the incident timeline by Tuesday, June 30, 2026; no deadline specified.” Không đạt.
- **False-positive hallucination của scorer cũ**, `0032`: “Uma will organize the contact directory by no deadline specified.” Không phải bịa ngày hạn; vẫn không đạt grammar đã khóa.
- **Rubric bỏ sót câu đúng nghĩa**, `0003`: cả base và adapter trả “Sam will publish the rollout checklist no later than Friday, May 1, 2026.” Scorer giữ uncertain/incorrect thay vì sửa rubric sau test.

Không loại bất kỳ mẫu nào khỏi mẫu số. Toàn bộ dev và test, cả bản gốc lẫn bản chấm sửa lỗi, nằm trong `reports/handoff/`.

## Smoke, reload và tài nguyên thật

Smoke **2 bước** qua trước khi tăng lên 300 bước. Nhãn gốc được bảo toàn, padding target là `-100`; chỉ LoRA trainable; gradient adapter hữu hạn và khác 0; ma trận LoRA B khác 0; toàn bộ tham số CPU FP32. Safetensors được nạp trong process compare mới và **từng tensor khớp tuyệt đối** với file đã lưu. Smoke output chưa đổi so với base: reload chứng minh weights được nạp, không chứng minh chất lượng. Các comparison đầy đủ cũng qua kiểm tra tensor; 39/40 prediction test thay đổi.

| Lượt train | Bước / LR | Thời gian trainer* | Toàn process train | Peak RSS process |
| --- | --- | ---: | ---: | ---: |
| Smoke | 2 / `5e-5` | 2,919 s | 11,692 s | 799,63 MiB |
| Ban đầu | 300 / `5e-5` | 133,268 s | 140,966 s | 830,52 MiB |
| Một thay đổi | 300 / `5e-4` | 133,818 s | 141,523 s | 830,36 MiB |

*Timer trainer bắt đầu sau imports, gồm load/tokenize/train/save. Manifest: [smoke](handoff/smoke-manifest.json), [ban đầu](handoff/initial-manifest.json), [thay đổi LR](handoff/alternative-manifest.json).

**Toàn workload container** gồm unit tests, validate, smoke + reload, hai lượt train, hai dev comparison, selection, test comparison, HTTP/MCP acceptance và recovery: **528,095 giây (~8,80 phút)**. Cgroup `memory.peak` **1.214.369.792 byte = 1.158,11 MiB (~1,13 GiB)**; `memory.max=4.294.967.296`, `memory.swap.max=0`, `cpu.max=125000 100000`; không OOM. Đây là peak toàn cgroup, không chỉ RSS trainer. [Lệnh, thời gian từng process và cgroup](handoff/workload.json).

Container local dùng image `bernix-ai:v1-local`, ID `sha256:5f504721770cc66801f4b304f69b6ef47f26ecc757929ddd2a225921c073356b`, source hiện tại mount read-only, chỉ `var/` writable; cache model read-only và network disabled. Không build/download mới trong lượt này. Torch `2.16.0+cpu`, Transformers `4.57.6`, PEFT `0.22.0`, datasets `4.8.5`, tokenizers `0.22.2`.

Lượt kiểm thử và chấm lại lỗi scorer chạy trong container riêng cùng quota, **3,753 giây**, peak **76.046.336 byte**; không load model, train hay inference. [Bằng chứng](handoff/scoring-correction-workload.json). Các quota này chỉ xác minh container local, **không xác minh tài khoản/quota Altare**.

## Lệnh thực sự đã chạy và kiểm thử

Các lệnh chính từ gốc repo (chi tiết argv/cwd của từng subprocess trong hai `workload.json`):

```bash
python3 recipes/handoff/generate.py --check
.venv/bin/python -m bernix.handoff_recipe validate --tokenizer
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
python3 -m unittest tests.test_handoff_recipe tests.test_argument_recipe -q

docker run --rm --name bernix-handoff-local-eval --network none \
  --cpus 1.25 --memory 4g --memory-swap 4g --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD,dst=/app,readonly" \
  --mount "type=bind,src=$PWD/var,dst=/app/var" \
  --mount "type=bind,src=$HOME/.cache/huggingface,dst=/data/huggingface,readonly" \
  bernix-ai:v1-local python scripts/run_handoff_experiment.py \
  --output var/handoff-evaluation
```

Runner thực sự chạy `train --steps 2`, compare smoke ở process mới, `train --steps 300`, compare dev, `train --steps 300 --learning-rate 0.0005`, compare dev, select, compare test một lần, rồi `tests/run_acceptance.py` và `tests/recovery_acceptance.py` trong cwd `var/handoff-evaluation/legacy`. Cả hai test integration **qua**: auth, wrong owner/revision, approval, idempotency, cancel, ZIP/reload/expiry/persistence, queue gate, crash/restart và timeout. Không đụng các báo cáo acceptance cũ.

Sau sửa scorer, container quota tương tự thực sự chạy suite và các lệnh sau, **không compare/train lại**:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python recipes/handoff/generate.py --check
python -m bernix.handoff_recipe rescore --comparison var/handoff-evaluation/initial-dev --output var/handoff-scoring-correction/initial-dev
python -m bernix.handoff_recipe rescore --comparison var/handoff-evaluation/alternative-dev --output var/handoff-scoring-correction/alternative-dev
python -m bernix.handoff_recipe rescore --comparison var/handoff-evaluation/test --output var/handoff-scoring-correction/test
python3 -m compileall -q bernix/handoff_recipe.py bernix/trainer.py recipes/handoff/generate.py scripts/run_handoff_experiment.py tests/test_handoff_recipe.py
git diff --check
```

Suite ban đầu **49/49**, suite cuối sau hai regression tests **51/51**. Model-free recipe tests cũng qua. Compileall và `git diff --check` qua. Không coi các kiểm tra này là lint; không có ruff local trong môi trường này.

## Kết luận và giới hạn

**Không nâng recipe thành mặc định; chưa gắn nhãn ứng viên dùng thật.** Có adapter thật cải thiện một benchmark đã khóa (14/40 so với 0/40 canonical), và audit không thấy tăng bịa ngày/giờ trên 10 ca không có deadline. Tuy nhiên, 26/40 vẫn không đạt rubric, nhiều lỗi người/hạn cũ là lỗi nội dung nghiêm trọng, câu không có hạn chưa đạt định dạng, và độ nhạy paraphrase lớn. Mẫu chỉ có 20 tình huống test phụ thuộc theo cặp; không phải 40 quan sát độc lập. Kết quả chưa chứng minh độ tin cậy cần thiết cho bàn giao công việc thực tế.

Corpus là các cập nhật công việc ngắn theo template, không phải hội thoại chat tự nhiên nhiều lượt; không đánh giá trường hợp thiếu owner/action. Rubric canonical làm lẫn cải thiện định dạng với ngữ nghĩa; chưa có đánh giá độc lập hay kiểm định thống kê trên dữ liệu thật. Lỗi scorer sau test đã được giữ dấu vết. Không lấy ROUGE, weights hoặc cấu hình GPU từ repo tham chiếu. Không thử KEEP/ASK/NARROW tùy chọn: ưu tiên hoàn tất milestone, kiểm tra lỗi chấm và bàn giao bằng chứng. Dot/live OAuth, Altare, cold-cache download và triển khai cloud chưa được xác minh ở lượt này.
