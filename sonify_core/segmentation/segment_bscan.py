import argparse
import onnxruntime as ort
import numpy as np
import os
import cv2


ONNX_PATH = "../BScanSeg/BScanSeg/data/segmentation.onnx"
IMG_PATH = ""

# Lazy loading - session only created when actually needed
_session = None
_input_name = None

def get_session():
    global _session, _input_name
    if _session is None:
        _session = ort.InferenceSession(ONNX_PATH)
        _input_name = _session.get_inputs()[0].name
    return _session, _input_name

color_map = np.array([
    [0, 0, 0],        
    [255, 99, 71],    
    [60, 179, 113],   
    [30, 144, 255],    
    [255, 215, 0],
], dtype=np.uint8)


def read_bscan_image_as_tensor(path):
    img = cv2.imread(path)
    orig_shape = img.shape
    img = cv2.resize(img, (256, 256))
    img = img.astype(np.float32) / 255.0
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    input_tensor = img[np.newaxis, np.newaxis, :, :]
    return input_tensor, orig_shape

def get_probabilities(bscan_tensor, onnx_session=None, input_name=None):
    sess, inp = get_session()
    inputs = {inp: bscan_tensor}
    outputs = sess.run(None, inputs)
    probs = outputs[0].squeeze()
    return probs


def extrapolate_retina_old(segmentation, cls_to_use=2):
    height, width = segmentation.shape
    for col in range(width):
        seg_col = segmentation[:, col]
        for row in range(height):
            if seg_col[row] == 2:
                if not 3 in list(np.unique(seg_col[row:])):
                    break
                for k in range(row, height):
                    if seg_col[k] == 3:
                        break
                    if seg_col[k] != 2:
                        seg_col[k] = cls_to_use
                break
        segmentation[:, col] = seg_col
    return segmentation

def extrapolate_retina(segmentation, cls_to_use=4):
    seg = segmentation.copy()
    H, W = seg.shape
    rows = np.arange(H)[:, None]

    is_two = seg == 2
    has_two = is_two.any(axis=0)
    first_two = np.argmax(is_two, axis=0)
    first_two[~has_two] = -1

    first_three = np.full(W, -1)
    for col in np.where(has_two)[0]:
        r2 = first_two[col]
        below = np.where(seg[r2:, col] == 3)[0]
        if len(below) > 0:
            first_three[col] = r2 + below[0]

    valid = first_three > 0

    r2 = first_two[valid]
    r3 = first_three[valid]

    R2 = r2[None, :]
    R3 = r3[None, :]

    fill_mask = ((rows >= R2) & (rows < R3))

    full_mask = np.zeros_like(seg, dtype=bool)
    valid_cols = np.where(valid)[0]
    full_mask[:, valid_cols] = fill_mask

    safe_mask = full_mask & (seg != 2) & (seg != 3)

    seg[safe_mask] = cls_to_use
    return seg

def thicken_rpe(segmentation, percentage=0.02):
    height, width = segmentation.shape
    new_segmentation = segmentation.copy()
    thickness = int(height * percentage)
    for col in range(width):
        seg_col = segmentation[:, col]
        rpe_indices = np.where(seg_col == 3)[0]
        for idx in rpe_indices:
            start = max(0, idx - thickness)
            end = min(height, idx + thickness + 1)
            new_segmentation[start:end, col] = 3
    return new_segmentation

def thicken_rpe_down(segmentation, no_pixels=20, cls=3):
    height, width = segmentation.shape
    new_segmentation = segmentation.copy()
    for col in range(width):
        seg_col = segmentation[:, col]
        rpe_indices = np.where(seg_col == cls)[0]
        for idx in rpe_indices:
            start = idx
            end = min(height, idx + no_pixels + 1)
            new_segmentation[start:end, col] = cls
    return new_segmentation

def thicken_retina(segmentation, thickness=10, cls=3):
    height, width = segmentation.shape
    new_segmentation = segmentation.copy()
    for col in range(width):
        seg_col = segmentation[:, col]
        rpe_indices = np.where(seg_col == cls)[0]
        for idx in rpe_indices:
            start = idx
            end = min(height, idx + thickness + 1)
            new_segmentation[start:end, col] = cls
    return new_segmentation

def remap_segments(segmentation):
    remapped = segmentation.copy()
    remapped[segmentation == 0] = 0
    remapped[segmentation == 3] = 1
    remapped[segmentation == 1] = 2
    remapped[segmentation == 2] = 3
    return remapped

def segment_bscan(img, threshold=0.5):
    orig_size = img.shape
    img = cv2.resize(img, (256, 256))
    img = img.astype(np.float32) / 255.0
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    input_tensor = img[np.newaxis, np.newaxis, :, :]
    probs = get_probabilities(input_tensor)
    segmentation = np.argmax(probs, 0)
    segmentation = cv2.resize(segmentation.astype(np.uint8), (orig_size[1], orig_size[0]), interpolation=cv2.INTER_NEAREST)
    return segmentation

def segment_folder(folder_path, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    for filename in os.listdir(folder_path):
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            img_path = os.path.join(folder_path, filename)
            bscan_tensor, orig_shape = read_bscan_image_as_tensor(img_path)
            segmentation = segment_bscan(bscan_tensor)
            segmentation = remap_segments(segmentation)
            segmentation = extrapolate_retina(segmentation)
            segmentation = cv2.resize(segmentation.astype(np.uint8), (orig_shape[1], orig_shape[0]), interpolation=cv2.INTER_NEAREST)
            output_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_path, segmentation)
            print(f"Saved segmentation to: {output_path}")

def segment_dataset_recursive(root_folder, output_root=None, skip_existing=True):
    if output_root is None:
        output_root = root_folder
    processed_count = 0
    skipped_count = 0
    print(f"🔍 Scanning dataset: {root_folder}")
    print("=" * 60)
    for root, dirs, files in os.walk(root_folder):
        image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
        if image_files:
            relative_path = os.path.relpath(root, root_folder)
            if output_root == root_folder:
                output_folder = root + "_seg"
            else:
                output_folder = os.path.join(output_root, relative_path + "_seg")
            if skip_existing and os.path.exists(output_folder) and os.listdir(output_folder):
                print(f"⏭️  Skipping (already exists): {relative_path}")
                skipped_count += 1
                continue
            print(f"🔄 Processing: {relative_path}")
            try:
                segment_folder(root, output_folder)
                processed_count += 1
                print(f"   ✅ Completed successfully!")
            except Exception as e:
                print(f"   ❌ Error: {str(e)}")
                continue
    print("=" * 60)
    print(f"📊 Summary:")
    print(f"   ✅ Processed: {processed_count} folders")
    print(f"   ⏭️  Skipped: {skipped_count} folders")

def segment_specific_experiments(root_folder, date_patterns=None, experiment_patterns=None, output_root=None):
    if output_root is None:
        output_root = root_folder
    processed_count = 0
    for date_folder in os.listdir(root_folder):
        date_path = os.path.join(root_folder, date_folder)
        if not os.path.isdir(date_path):
            continue
        if date_patterns and not any(pattern in date_folder for pattern in date_patterns):
            continue
        for exp_folder in os.listdir(date_path):
            exp_path = os.path.join(date_path, exp_folder)
            if not os.path.isdir(exp_path):
                continue
            if experiment_patterns and not any(pattern in exp_folder for pattern in experiment_patterns):
                continue
            files = os.listdir(exp_path)
            image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            if image_files:
                relative_path = os.path.join(date_folder, exp_folder)
                if output_root == root_folder:
                    output_folder = exp_path + "_seg"
                else:
                    output_folder = os.path.join(output_root, relative_path + "_seg")
                try:
                    segment_folder(exp_path, output_folder)
                    processed_count += 1
                except Exception as e:
                    print(f"   ❌ Error: {str(e)}")
                    continue
    print(f"📊 Summary: Processed {processed_count} experiments")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Segment B-scan images using ONNX model')
    parser.add_argument('--input_folder', type=str)
    parser.add_argument('--dataset_root', type=str)
    parser.add_argument('--output_root', type=str)
    parser.add_argument('--recursive', action='store_true')
    parser.add_argument('--skip_existing', action='store_true', default=True)
    parser.add_argument('--dates', nargs='*')
    parser.add_argument('--experiments', nargs='*')
    args = parser.parse_args()
    if args.dataset_root and args.recursive:
        segment_dataset_recursive(root_folder=args.dataset_root, output_root=args.output_root, skip_existing=args.skip_existing)
    elif args.dataset_root and (args.dates or args.experiments):
        segment_specific_experiments(root_folder=args.dataset_root, date_patterns=args.dates, experiment_patterns=args.experiments, output_root=args.output_root)
    elif args.input_folder:
        output_folder = args.input_folder + "_seg"
        segment_folder(args.input_folder, output_folder)
    else:
        print("❌ Error: Please provide either --input_folder or --dataset_root")
        parser.print_help()
    print("🎉 All done!")