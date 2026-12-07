"""Image preprocessing and features used by the Task 2, 3 and 4A notebooks."""


import cv2
import numpy as np
from skimage.feature import hog


# Shared routines from task2-data-pipeline.ipynb.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_rgb(img):
    require(isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[2] == 3
            and img.shape[0] > 0 and img.shape[1] > 0 and img.dtype == np.uint8,
            'Cần ảnh RGB uint8 không rỗng, shape (H,W,3)')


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


# Shared routines from task3-image-preprocessing.ipynb.


def gray_check(gray):
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError('Cần ảnh gray uint8 không rỗng')


def rgb_to_hsv(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError('Cần RGB uint8 (H,W,3)')
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


def histogram(channel, bins=256, upper=256):
    gray_check(channel)
    if channel.max() >= upper:
        raise ValueError('Giá trị vượt miền histogram')
    counts, edges = np.histogram(channel, bins=bins, range=(0,upper))
    return counts.astype(np.float64)/channel.size, edges


def gamma_gray(gray, gamma=0.6):
    gray_check(gray)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('Gamma phải dương')
    lut = np.rint(255*(np.arange(256,dtype=np.float64)/255)**gamma).astype(np.uint8)
    return cv2.LUT(gray,lut)


def enhance_value(rgb, method, gamma=0.6, clip_limit=2.0, grid=(8,8)):
    hsv = rgb_to_hsv(rgb)
    v = hsv[:,:,2]
    if method == 'gamma':
        v = gamma_gray(v,gamma)
    elif method == 'he':
        v = cv2.equalizeHist(v)
    elif method == 'clahe':
        v = cv2.createCLAHE(clipLimit=clip_limit,tileGridSize=tuple(grid)).apply(v)
    else:
        raise ValueError('method phải là gamma, he hoặc clahe')
    hsv[:,:,2] = v
    return cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)


def smooth(gray, method, k=3):
    gray_check(gray)
    if k not in (3,5):
        raise ValueError('Task 3 dùng k=3 hoặc 5')
    if method == 'average':
        return cv2.blur(gray,(k,k),borderType=cv2.BORDER_REFLECT_101)
    if method == 'gaussian':
        return cv2.GaussianBlur(gray,(k,k),0,borderType=cv2.BORDER_REFLECT_101)
    if method == 'median':
        return cv2.medianBlur(gray,k) # BORDER_REPLICATE nội bộ
    raise ValueError('Bộ lọc không hợp lệ')


def sobel(gray):
    gray_check(gray)
    gx = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3,borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3,borderType=cv2.BORDER_REFLECT_101)
    return gx,gy,np.hypot(gx,gy),np.arctan2(gy,gx)


def canny(gray, low=50, high=150):
    if not 0 <= low < high:
        raise ValueError('Ngưỡng Canny không hợp lệ')
    return cv2.Canny(smooth(gray,'gaussian'),low,high,apertureSize=3,L2gradient=False)


def fft_spectrum(gray):
    gray_check(gray)
    fs = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    return fs,np.log1p(np.abs(fs)),np.angle(fs)


# Shared routines from task4a-feature-extraction.ipynb.
DIMS = {'hsv': 32, 'hog': 1764, 'fft': 16}
HSV_SIZE = 224
GRAY_SIZE = 128
BINS = (16, 8, 8)
UPPERS = (180, 256, 256)
RINGS = 16
# Fixed radial frequency geometry, including corners and excluding DC.
_f = np.fft.fftshift(np.fft.fftfreq(GRAY_SIZE))
_r = np.hypot(_f[:, None], _f[None, :])
_ring = np.minimum((_r / np.sqrt(0.5) * RINGS).astype(int), RINGS - 1)
_mask = _r > 0
_counts = np.bincount(_ring[_mask], minlength=RINGS)
_window = np.outer(np.hanning(GRAY_SIZE), np.hanning(GRAY_SIZE))
assert np.all(_counts > 0)


def hsv_descriptor(rgb224):
    if rgb224.shape != (HSV_SIZE, HSV_SIZE, 3):
        raise ValueError('HSV requires RGB 224x224')
    hsv = rgb_to_hsv(rgb224)
    return np.concatenate([histogram(hsv[:, :, i], b, u)[0]
                           for i, (b, u) in enumerate(zip(BINS, UPPERS))]).astype(np.float32)


def hog_descriptor(gray128, visualize=False):
    if gray128.shape != (GRAY_SIZE, GRAY_SIZE) or gray128.dtype != np.uint8:
        raise ValueError('HOG requires gray uint8 128x128')
    result = hog(gray128, orientations=9, pixels_per_cell=(16, 16),
                 cells_per_block=(2, 2), block_norm='L2-Hys',
                 visualize=visualize, transform_sqrt=False, feature_vector=True,
                 channel_axis=None)
    if visualize:
        features, vis = result
        return features.astype(np.float32), vis
    return result.astype(np.float32)


def fft_descriptor(gray128):
    if gray128.shape != (GRAY_SIZE, GRAY_SIZE) or gray128.dtype != np.uint8:
        raise ValueError('FFT requires gray uint8 128x128')
    x = gray128.astype(np.float64)
    x = (x - x.mean()) * _window
    fs = np.fft.fftshift(np.fft.fft2(x, norm='ortho'))
    log_mag = np.log1p(np.abs(fs))
    sums = np.bincount(_ring[_mask], weights=log_mag[_mask], minlength=RINGS)
    return (sums / _counts).astype(np.float32)


def extract_rgb(rgb):
    # Each size is resized directly from original, not from another resized image.
    rgb224 = resize_rgb(rgb, HSV_SIZE)
    gray128 = to_gray(resize_rgb(rgb, GRAY_SIZE))
    result = {'hsv': hsv_descriptor(rgb224), 'hog': hog_descriptor(gray128),
              'fft': fft_descriptor(gray128)}
    for name, a in result.items():
        if a.shape != (DIMS[name],) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f'Invalid feature {name}')
    return result
