import os
import re
import cv2
import numpy as np
import pandas as pd
import pytesseract

# ---------------- CONFIG ----------------
SCREEN_DIR = "./list_screens"
OUTPUT_CSV = "bsrt_events_list_structured.csv"

# If your screenshots are already "table-only" (via element.screenshot),
# keep this False. If they include margins/noise, set True to crop borders a bit.
TRIM_BORDERS = False
BORDER_TRIM_PCT = 0.01

# Tesseract settings: treat as single line text in each cell for better accuracy
TESS_CONFIG_CELL = "--oem 3 --psm 7"

# Minimum cell size to keep (filters out noise)
MIN_CELL_W = 40
MIN_CELL_H = 18

# ---------------- HELPERS ----------------
def natural_sort_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def trim_borders(img):
    h, w = img.shape[:2]
    dx = int(w * BORDER_TRIM_PCT)
    dy = int(h * BORDER_TRIM_PCT)
    return img[dy:h-dy, dx:w-dx]

def preprocess(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # binarize (invert so lines are white-ish on black background)
    bw = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        15, 10
    )
    return gray, bw

def detect_table_lines(bw):
    """
    Find horizontal and vertical lines using morphology.
    """
    h, w = bw.shape

    # Kernels tuned for typical tables; adjust if needed
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 30), 1))
    vertical_kernel   = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 30)))

    # Detect horizontal lines
    horiz = cv2.erode(bw, horizontal_kernel, iterations=1)
    horiz = cv2.dilate(horiz, horizontal_kernel, iterations=1)

    # Detect vertical lines
    vert = cv2.erode(bw, vertical_kernel, iterations=1)
    vert = cv2.dilate(vert, vertical_kernel, iterations=1)

    # Combine
    grid = cv2.bitwise_or(horiz, vert)
    return horiz, vert, grid

def find_cells_from_grid(grid):
    """
    Cells are the white rectangles enclosed by the grid.
    We find contours on the grid and treat bounding rects as cells.
    """
    contours, _ = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    rects = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= MIN_CELL_W and h >= MIN_CELL_H:
            rects.append((x, y, w, h))

    # Remove near-duplicates (contours often overlap)
    rects = dedupe_rects(rects)
    return rects

def dedupe_rects(rects, iou_thresh=0.85):
    """
    Simple NMS to remove duplicates by IoU.
    """
    if not rects:
        return rects

    rects = sorted(rects, key=lambda r: (r[1], r[0], r[2], r[3]))
    keep = []

    def iou(a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = aw * ah
        area_b = bw * bh
        union = area_a + area_b - inter
        return inter / union if union else 0

    for r in rects:
        duplicate = False
        for k in keep:
            if iou(r, k) > iou_thresh:
                duplicate = True
                break
        if not duplicate:
            keep.append(r)

    return keep

def cluster_positions(vals, tol=10):
    """
    Cluster 1D positions (like y coords) into groups representing rows/cols.
    """
    vals = sorted(vals)
    clusters = []
    for v in vals:
        if not clusters or abs(v - clusters[-1][-1]) > tol:
            clusters.append([v])
        else:
            clusters[-1].append(v)
    # take median of each cluster
    return [int(np.median(c)) for c in clusters]

def build_table_cells(rects):
    """
    Determine row/col indices based on x/y clustering.
    """
    xs = [x for x, y, w, h in rects]
    ys = [y for x, y, w, h in rects]

    col_keys = cluster_positions(xs, tol=12)
    row_keys = cluster_positions(ys, tol=10)

    # Map x/y to nearest cluster index
    def nearest_idx(v, keys):
        return int(np.argmin([abs(v - k) for k in keys]))

    cells = []
    for x, y, w, h in rects:
        r = nearest_idx(y, row_keys)
        c = nearest_idx(x, col_keys)
        cells.append({"r": r, "c": c, "x": x, "y": y, "w": w, "h": h})

    # Sort by row then col
    cells.sort(key=lambda d: (d["r"], d["c"], d["x"]))
    return cells

def ocr_cell(gray, cell):
    x, y, w, h = cell["x"], cell["y"], cell["w"], cell["h"]

    pad = 2
    x1 = max(0, x + pad)
    y1 = max(0, y + pad)
    x2 = min(gray.shape[1], x + w - pad)
    y2 = min(gray.shape[0], y + h - pad)

    roi = gray[y1:y2, x1:x2]

    # Light denoise + re-binarize for OCR
    roi = cv2.GaussianBlur(roi, (3, 3), 0)
    roi_bw = cv2.adaptiveThreshold(
        roi, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        15, 5
    )

    text = pytesseract.image_to_string(roi_bw, config=TESS_CONFIG_CELL)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def page_to_dataframe(img_path, page_num):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {img_path}")

    if TRIM_BORDERS:
        img_bgr = trim_borders(img_bgr)

    gray, bw = preprocess(img_bgr)
    horiz, vert, grid = detect_table_lines(bw)

    rects = find_cells_from_grid(grid)
    if len(rects) < 10:
        # If line detection failed, fall back to contours on bw (last resort)
        rects = find_cells_from_grid(bw)

    cells = build_table_cells(rects)

    # Build matrix
    max_r = max(c["r"] for c in cells) if cells else -1
    max_c = max(c["c"] for c in cells) if cells else -1
    mat = [["" for _ in range(max_c + 1)] for __ in range(max_r + 1)]

    for cell in cells:
        mat[cell["r"]][cell["c"]] = ocr_cell(gray, cell)

    # Heuristic: first non-empty row is header
    header_row_idx = None
    for i, row in enumerate(mat):
        nonempty = sum(1 for v in row if v.strip())
        if nonempty >= max(3, int(len(row) * 0.4)):
            header_row_idx = i
            break

    if header_row_idx is None:
        header_row_idx = 0

    headers = mat[header_row_idx]
    headers = [h if h else f"col_{i}" for i, h in enumerate(headers)]

    # Data rows = rows after header
    data_rows = []
    for i in range(header_row_idx + 1, len(mat)):
        row = mat[i]
        # Skip near-empty rows
        if sum(1 for v in row if v.strip()) < 2:
            continue
        data_rows.append(row)

    df = pd.DataFrame(data_rows, columns=headers)
    df.insert(0, "Page", page_num)
    df.insert(1, "Image", os.path.basename(img_path))
    return df

# ---------------- MAIN ----------------
imgs = [f for f in os.listdir(SCREEN_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
imgs.sort(key=natural_sort_key)

all_dfs = []
for f in imgs:
    m = re.search(r"(\d+)", f)
    page_num = int(m.group(1)) if m else None
    path = os.path.join(SCREEN_DIR, f)
    print(f"Processing {f} (page={page_num})")

    try:
        df = page_to_dataframe(path, page_num)
        all_dfs.append(df)
    except Exception as e:
        print(f"  ⚠️ Failed on {f}: {e}")

if not all_dfs:
    raise SystemExit("No tables parsed successfully.")

out = pd.concat(all_dfs, ignore_index=True)

# Drop fully-empty columns
out = out.dropna(axis=1, how="all")
out.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Wrote {len(out)} rows to {OUTPUT_CSV}")
