"""Original, hand-authored scenarios; no PDF/book transcription or network I/O."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Each scenario contains three contrast pairs. All six variants stay together.
# fields: id, observation, broad conclusion, bounded conclusion, conditional,
#         denied antecedent, denied consequent, asserted consequent, claim, outsider.
TRAIN = [
    ('tea', 'Ba khách khen trà.', 'Mọi khách đều thích trà.', 'Cả ba khách ấy thích trà.', 'Nếu trà nóng thì cốc ấm.', 'Trà không nóng.', 'Cốc không ấm.', 'Cốc ấm.', 'Trà này ngon', 'thợ sửa xe'),
    ('bus', 'Hai chuyến xe đến sớm.', 'Mọi chuyến xe đều đến sớm.', 'Cả hai chuyến ấy đến sớm.', 'Nếu xe hỏng thì chuyến bị hủy.', 'Xe không hỏng.', 'Chuyến không bị hủy.', 'Chuyến bị hủy.', 'Tuyến xe này tốt', 'ca sĩ'),
    ('seed', 'Ba hạt đậu đã nảy mầm.', 'Mọi hạt đậu đều nảy mầm.', 'Cả ba hạt ấy đã nảy mầm.', 'Nếu đất khô thì cây héo.', 'Đất không khô.', 'Cây không héo.', 'Cây héo.', 'Giống đậu này tốt', 'diễn viên'),
    ('library', 'Hai sách mượn có lỗi in.', 'Mọi sách ở thư viện đều có lỗi in.', 'Cả hai sách ấy có lỗi in.', 'Nếu sách rách thì phải sửa.', 'Sách không rách.', 'Không phải sửa sách.', 'Phải sửa sách.', 'Sách này đáng đọc', 'vận động viên'),
    ('bread', 'Ba ổ bánh thử đều giòn.', 'Mọi ổ bánh ở tiệm đều giòn.', 'Cả ba ổ ấy đều giòn.', 'Nếu bánh cháy thì bị bỏ.', 'Bánh không cháy.', 'Bánh không bị bỏ.', 'Bánh bị bỏ.', 'Bánh này ngon', 'thợ điện'),
    ('exam', 'Hai bài thi thử đều dễ.', 'Mọi bài thi đều dễ.', 'Cả hai bài ấy đều dễ.', 'Nếu chép bài thì bị phạt.', 'Không chép bài.', 'Không bị phạt.', 'Bị phạt.', 'Đề thi này hay', 'đầu bếp'),
    ('battery', 'Ba pin thử đều bền.', 'Mọi pin của hãng đều bền.', 'Cả ba pin ấy đều bền.', 'Nếu pin cạn thì đèn tắt.', 'Pin không cạn.', 'Đèn không tắt.', 'Đèn tắt.', 'Pin này an toàn', 'nhà thơ'),
    ('clinic', 'Hai bệnh nhân khen phòng khám.', 'Mọi bệnh nhân đều khen phòng khám.', 'Cả hai bệnh nhân ấy khen phòng khám.', 'Nếu sốt thì cần khám.', 'Không sốt.', 'Không cần khám.', 'Cần khám.', 'Thuốc này hiệu quả', 'cầu thủ'),
    ('rain', 'Ba buổi sáng có mưa.', 'Mọi buổi sáng đều có mưa.', 'Cả ba buổi ấy có mưa.', 'Nếu bão đến thì cảng đóng.', 'Bão không đến.', 'Cảng không đóng.', 'Cảng đóng.', 'Dự báo này đúng', 'thợ may'),
    ('phone', 'Hai máy thử có màn sáng.', 'Mọi máy của hãng đều có màn sáng.', 'Cả hai máy ấy có màn sáng.', 'Nếu máy rơi thì vỏ nứt.', 'Máy không rơi.', 'Vỏ không nứt.', 'Vỏ nứt.', 'Máy này tốt', 'người mẫu'),
    ('rice', 'Ba bao gạo thử đều thơm.', 'Mọi bao gạo trong kho đều thơm.', 'Cả ba bao ấy đều thơm.', 'Nếu kho dột thì gạo ướt.', 'Kho không dột.', 'Gạo không ướt.', 'Gạo ướt.', 'Gạo này sạch', 'tay đua'),
    ('swim', 'Hai học viên bơi giỏi.', 'Mọi học viên đều bơi giỏi.', 'Cả hai học viên ấy bơi giỏi.', 'Nếu hồ bẩn thì đóng hồ.', 'Hồ không bẩn.', 'Không đóng hồ.', 'Đóng hồ.', 'Bơi kiểu này tốt', 'thợ mộc'),
    ('parcel', 'Ba bưu kiện đến muộn.', 'Mọi bưu kiện đều đến muộn.', 'Cả ba kiện ấy đến muộn.', 'Nếu thiếu tem thì thư bị trả.', 'Thư không thiếu tem.', 'Thư không bị trả.', 'Thư bị trả.', 'Dịch vụ này tốt', 'ca sĩ'),
    ('museum', 'Hai khách thích tranh.', 'Mọi khách đều thích tranh.', 'Cả hai khách ấy thích tranh.', 'Nếu tranh giả thì bị gỡ.', 'Tranh không giả.', 'Tranh không bị gỡ.', 'Tranh bị gỡ.', 'Tranh này đẹp', 'võ sĩ'),
    ('hotel', 'Ba phòng xem đều sạch.', 'Mọi phòng khách sạn đều sạch.', 'Cả ba phòng ấy đều sạch.', 'Nếu có cháy thì chuông reo.', 'Không có cháy.', 'Chuông không reo.', 'Chuông reo.', 'Khách sạn này tốt', 'nhà thơ'),
    ('shoe', 'Hai đôi giày thử đều êm.', 'Mọi giày của hãng đều êm.', 'Cả hai đôi ấy đều êm.', 'Nếu đế thủng thì chân ướt.', 'Đế không thủng.', 'Chân không ướt.', 'Chân ướt.', 'Giày này bền', 'đầu bếp'),
    ('fish', 'Ba cá bắt được đều nhỏ.', 'Mọi cá trong hồ đều nhỏ.', 'Cả ba cá ấy đều nhỏ.', 'Nếu nước cạn thì cá chết.', 'Nước không cạn.', 'Cá không chết.', 'Cá chết.', 'Cá này ăn được', 'diễn viên'),
    ('printer', 'Hai tờ in thử đều nhòe.', 'Mọi tờ máy in đều nhòe.', 'Cả hai tờ ấy đều nhòe.', 'Nếu hết mực thì bản in trắng.', 'Không hết mực.', 'Bản in không trắng.', 'Bản in trắng.', 'Máy in này tốt', 'vũ công'),
    ('market', 'Ba quầy ghé đều bán rẻ.', 'Mọi quầy trong chợ đều bán rẻ.', 'Cả ba quầy ấy đều bán rẻ.', 'Nếu chợ ngập thì quầy đóng.', 'Chợ không ngập.', 'Quầy không đóng.', 'Quầy đóng.', 'Giá này hợp lý', 'cầu thủ'),
    ('music', 'Hai buổi diễn đều kín chỗ.', 'Mọi buổi diễn đều kín chỗ.', 'Cả hai buổi ấy đều kín chỗ.', 'Nếu mất điện thì loa tắt.', 'Không mất điện.', 'Loa không tắt.', 'Loa tắt.', 'Bản nhạc này hay', 'thợ hàn'),
]
# New situations: access credentials, structural inspection, archaeology,
# recycling contamination and software checks; not renamed train characters.
TEST = [
    ('badge', 'Ba thẻ thử đều mở được cổng.', 'Mọi thẻ đều mở được cổng.', 'Cả ba thẻ ấy mở được cổng.', 'Nếu thẻ hết hạn thì cổng khóa.', 'Thẻ chưa hết hạn.', 'Cổng không khóa.', 'Cổng khóa.', 'Quy tắc cấp thẻ này an toàn', 'đầu bếp'),
    ('bridge', 'Hai trụ cầu đo đều có vết nứt.', 'Mọi trụ cầu đều có vết nứt.', 'Cả hai trụ ấy có vết nứt.', 'Nếu tải quá mức thì cầu rung.', 'Tải không quá mức.', 'Cầu không rung.', 'Cầu rung.', 'Cầu này an toàn', 'ca sĩ'),
    ('pottery', 'Ba mảnh gốm tìm thấy đều đỏ.', 'Mọi gốm ở di chỉ đều đỏ.', 'Cả ba mảnh ấy đều đỏ.', 'Nếu mộ bị đào thì niêm phong rách.', 'Mộ không bị đào.', 'Niêm phong không rách.', 'Niêm phong rách.', 'Cổ vật này là thật', 'cầu thủ'),
    ('recycle', 'Hai thùng kiểm tra có lẫn nhựa.', 'Mọi thùng đều có lẫn nhựa.', 'Cả hai thùng ấy có lẫn nhựa.', 'Nếu lẫn dầu thì giấy bị loại.', 'Giấy không lẫn dầu.', 'Giấy không bị loại.', 'Giấy bị loại.', 'Cách tái chế này tốt', 'diễn viên'),
    ('software', 'Ba ca kiểm thử đều đạt.', 'Mọi ca kiểm thử đều đạt.', 'Cả ba ca ấy đều đạt.', 'Nếu mã lỗi thì kiểm thử trượt.', 'Mã không lỗi.', 'Kiểm thử không trượt.', 'Kiểm thử trượt.', 'Phần mềm này an toàn', 'người mẫu'),
]
LABELS = ['KHAI_QUAT_VOI', 'HOP_LE', 'PHU_DINH_TIEN_DE', 'CHUA_DU_DU_KIEN',
          'LAP_LUAN_VONG_TRON', 'VIEN_DAN_SAI_THAM_QUYEN']
PROMPT = 'Classify reasoning: {argument}\nLabel:'


def main():
    metadata = []
    for split, scenarios in [('train', TRAIN), ('test', TEST)]:
        rows = []
        for group, observed, broad, bounded, rule, not_p, not_q, q, claim, outsider in scenarios:
            arguments = [
                f'{observed} Vậy {broad[0].lower() + broad[1:]}',
                f'{observed} Vậy {bounded[0].lower() + bounded[1:]}',
                f'{rule} {not_p} Vậy {not_q[0].lower() + not_q[1:]}',
                f'{rule} {not_p} Vậy {q[0].lower() + q[1:]}',
                f'{claim} vì {claim[0].lower() + claim[1:]}.',
                f'{claim} vì một {outsider} nói vậy.',
            ]
            for index, (argument, label) in enumerate(zip(arguments, LABELS)):
                example_id = f'{group}-{index + 1}'
                rows.append({'input': PROMPT.format(argument=argument), 'output': label})
                metadata.append({'id': example_id, 'split': split, 'row': len(rows) - 1,
                                 'group_id': group, 'pair_id': f'{group}-{index // 2 + 1}'})
        (ROOT / f'{split}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    (ROOT / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
              for name in ['train.jsonl', 'test.jsonl', 'metadata.json']}
    (ROOT / 'frozen.json').write_text(json.dumps({'schema_version': 1, 'sha256': hashes}, indent=2) + '\n')


if __name__ == '__main__':
    main()
