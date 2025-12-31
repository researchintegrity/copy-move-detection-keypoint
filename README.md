# Copy-Move Detection (Keypoint-based)

Keypoint-based copy-move detection for identifying duplicated regions within or across images. Common use case: detecting potentially manipulated scientific images.

## Features

- **Single-image detection**: Finds copy-move forgery within the same image
- **Cross-image detection**: Detects copied regions between two images
- **Multiple descriptors**: OpenCV SIFT, RootSIFT, VLFeat SIFT+HEQ
- **Robust alignment**: MAGSAC++, RANSAC, LMEDS geometric verification
- **Flip detection**: Identifies horizontally flipped duplications

## Installation

```bash
pip install -r requirements.txt

# For VLFeat SIFT+HEQ (optional)
conda install -c conda-forge cyvlfeat
```

## Usage

```bash
# Single image detection
python src/run_detection.py --input image.png --output ./output

# Cross-image detection
python src/run_detection.py --input source.png target.png --output ./output

# With custom settings
python src/run_detection.py --input image.png --output ./output \
    --descriptor cv_rsift --alignment CV_MAGSAC --min-keypoints 20
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `--descriptor` | cv_rsift | cv_sift, cv_rsift, vlfeat_sift_heq |
| `--alignment` | CV_MAGSAC | CV_MAGSAC, CV_RANSAC, CV_LMEDS |
| `--min-keypoints` | 20 | Minimum matched keypoints |
| `--min-area` | 0.01 | Minimum shared area threshold |
| `--check-flip` | True | Detect flipped copies |

### Docker

```bash
docker build -t copy-move-keypoint .
docker run -v /path/to/images:/data copy-move-keypoint \
    --input /data/image.png --output /data/output
```

## Output

- `{basename}_mask.png` - Binary mask of detected regions
- `{basename}_matches.png` - Visualization of matched keypoints
- `{basename}_clusters.png` - Clustered match visualization

## License

AGPL-3.0 - See [LICENSE](LICENSE)
