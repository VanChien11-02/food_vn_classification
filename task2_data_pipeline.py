"""Task 2 – pipeline dùng chung, không chuẩn hóa pixel hoặc augmentation."""
import hashlib
import json
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import pandas as pd

REPO_ID = 'vchiendev/food_vn_classification'
REPO_TYPE = 'model'
CACHE_KEY = 'dd1a08753f303050e45f'
TASK1_REVISION = '221599cf222c9d2469d238e9fb0b39e017162604'
TASK1_DIR = f'task1_outputs/{CACHE_KEY}/cleaning_v1'
TASK1_FILES = ('manifest_sha256_filtered.csv', 'class_mapping.json', 'cleaning_summary.json')
EXPECTED_COUNTS = {'train': 17527, 'val': 2499, 'test': 5006}
N_CLASSES = 30
SPLIT_FOLDERS = {'train': 'Train', 'val': 'Validate', 'test': 'Test'}
SEED = 42


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_task1(token=None):
    """Tải 3 file cùng revision; không tải ảnh hoặc tính lại hash ảnh."""
    from huggingface_hub import hf_hub_download
    return {name: Path(hf_hub_download(repo_id=REPO_ID, repo_type=REPO_TYPE,
                filename=f'{TASK1_DIR}/{name}', revision=TASK1_REVISION, token=token))
            for name in TASK1_FILES}


def load_manifest(files):
    """Kiểm chứng hash của CSV và schema/mapping/split Task 1."""
    summary = json.loads(Path(files[TASK1_FILES[2]]).read_text(encoding='utf-8'))
    mapping = json.loads(Path(files[TASK1_FILES[1]]).read_text(encoding='utf-8'))
    manifest_path = Path(files[TASK1_FILES[0]])
    require(summary.get('cache_key') == CACHE_KEY, 'Sai cache key Task 1')
    require(summary.get('validation') == 'passed', 'Task 1 chưa kiểm chứng thành công')
    require(sha256_file(manifest_path) == summary.get('manifest_sha256'), 'Hash CSV không khớp summary')
    require(isinstance(mapping, dict) and len(mapping) == N_CLASSES, 'Mapping phải đủ 30 lớp')
    require(all(isinstance(k, str) and k and type(v) is int for k,v in mapping.items()), 'Mapping sai kiểu')
    require(set(mapping.values()) == set(range(N_CLASSES)), 'Class ID không liên tục hoặc trùng')
    df = pd.read_csv(manifest_path, dtype={'path':str,'relative_path':str,'split':str,
                 'class_name':str,'class_id':str,'sha256':str}, keep_default_na=False)
    cols = ['path','relative_path','split','class_name','class_id','sha256']
    require(set(cols).issubset(df.columns), f'Manifest thiếu cột: {set(cols)-set(df.columns)}')
    require(df[cols].ne('').all().all(), 'Manifest có trường rỗng')
    require(len(df) == sum(EXPECTED_COUNTS.values()) == summary.get('after'), 'Sai tổng số ảnh')
    require(df.groupby('split').size().to_dict() == EXPECTED_COUNTS, 'Sai số ảnh từng split')
    require(df.path.is_unique and df.relative_path.is_unique, 'Đường dẫn bị trùng')
    require(df.sha256.str.fullmatch(r'[0-9a-f]{64}').all() and df.sha256.is_unique, 'SHA256 không hợp lệ/trùng')
    require(df.class_id.str.fullmatch(r'[0-9]+').all(), 'class_id không phải số nguyên')
    df['class_id'] = df.class_id.astype(int)
    require(df.class_name.map(mapping).eq(df.class_id).all(), 'class_id không khớp mapping')
    require(all(set(g.class_name) == set(mapping) for _,g in df.groupby('split')), 'Có split thiếu lớp')
    return df, mapping, summary


def find_dataset_root(root=None):
    """Chỉ thử các mount đã biết; không tự quét dataset tạo lại split."""
    candidates = [Path(root)] if root is not None else [
        Path('/kaggle/input/datasets/quandang/vietnamese-foods'),
        Path('/kaggle/input/vietnamese-foods')]
    for candidate in candidates:
        if all((candidate/'Images'/folder).is_dir() for folder in SPLIT_FOLDERS.values()):
            return candidate.resolve()
    raise FileNotFoundError(f'Không tìm thấy root chứa Images/Train, Validate, Test: {candidates}. Chỉnh DATASET_ROOT.')


def attach_paths(df, root):
    """Giữ path gốc ở source_path, dựng path hiện tại từ relative_path."""
    root = find_dataset_root(root)
    paths = []
    for row in df.itertuples(index=False):
        rel = PurePosixPath(row.relative_path)
        require(not rel.is_absolute() and '..' not in rel.parts and '\\' not in row.relative_path,
                f'Relative path không hợp lệ: {row.relative_path}')
        require(len(rel.parts) >= 4 and rel.parts[:3] == ('Images', SPLIT_FOLDERS[row.split], row.class_name),
                f'Path không khớp split/nhãn: {row.relative_path}')
        paths.append(str(root.joinpath(*rel.parts)))
    out = df.copy()
    out['source_path'] = out['path']
    out['path'] = paths
    require(out.path.is_unique, 'Path sau khi dựng bị trùng')
    missing = [p for p in paths if not Path(p).is_file()]
    require(not missing, f'Thiếu {len(missing)} ảnh. Ví dụ: {missing[:5]}')
    return out


def split_manifest(df):
    return tuple(df.loc[df.split.eq(s)].reset_index(drop=True).copy() for s in ('train','val','test'))


def validate_rgb(img):
    require(isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[2] == 3
            and img.shape[0] > 0 and img.shape[1] > 0 and img.dtype == np.uint8,
            'Cần ảnh RGB uint8 không rỗng, shape (H,W,3)')


def read_rgb(path):
    """OpenCV đọc BGR, chuyển RGB đúng một lần; lỗi không bị bỏ qua."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'OpenCV không đọc được ảnh: {path}')
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    validate_rgb(rgb)
    return rgb


def resize_rgb(img, size):
    """size = int hoặc (width,height). Output shape (height,width,3)."""
    validate_rgb(img)
    if isinstance(size, (int, np.integer)):
        size = (int(size), int(size))
    require(isinstance(size, (tuple,list)) and len(size)==2 and
            all(isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_)) and x>0 for x in size),
            'size phải là số nguyên dương hoặc (width,height)')
    w,h = map(int,size)
    old_h,old_w = img.shape[:2]
    if (w,h)==(old_w,old_h):
        return img.copy()
    # INTER_AREA nếu không tăng chiều nào và giảm ít nhất một chiều.
    interpolation = cv2.INTER_AREA if w<=old_w and h<=old_h else cv2.INTER_LINEAR
    return cv2.resize(img,(w,h),interpolation=interpolation)


def to_gray(img):
    """RGB -> grayscale, giữ uint8 và kích thước không gian."""
    validate_rgb(img)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
