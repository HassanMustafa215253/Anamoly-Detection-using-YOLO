import cv2
from pathlib import Path
from ultralytics import YOLO
from collections import defaultdict


# Path to your trained classification model
MODEL_PATH = "runs/classify/train-6/weights/best.pt"

# Path to validation folder
VAL_PATH = Path("Split_Aitex/Val")


def main() -> None:
	model = YOLO(MODEL_PATH)
	
	# Track predictions
	results = defaultdict(list)  # {true_class: [predictions]}
	correct = 0
	total = 0
	
	# Get all image files from Val folder
	image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
	
	for class_folder in sorted(VAL_PATH.iterdir()):
		if not class_folder.is_dir():
			continue
		
		true_class = class_folder.name
		print(f"\nProcessing {true_class}...")
		
		# Get all images in this class folder
		images = [f for f in class_folder.iterdir() 
		          if f.suffix.lower() in image_extensions]
		
		for img_path in sorted(images):
			# Run prediction
			pred_results = model.predict(source=str(img_path), verbose=False)
			result = pred_results[0]
			
			pred_class = result.names[result.probs.top1] #type: ignore
			pred_conf = float(result.probs.top1conf) #type: ignore
			
			# Track result
			results[true_class].append({
				'image': img_path.name,
				'predicted': pred_class,
				'confidence': pred_conf,
				'correct': pred_class == true_class
			})
			
			if pred_class == true_class:
				correct += 1
			total += 1
			
			# Print per-image result
			status = "✓" if pred_class == true_class else "✗"
			print(f"  {status} {img_path.name}: {pred_class} ({pred_conf:.2%})")
	
	# Print summary
	print("\n" + "="*80)
	print("SUMMARY")
	print("="*80)
	
	accuracy = correct / total * 100 if total > 0 else 0
	print(f"Overall Accuracy: {correct}/{total} = {accuracy:.2f}%\n")
	
	# Per-class breakdown
	for class_name in sorted(results.keys()):
		class_preds = results[class_name]
		class_correct = sum(1 for p in class_preds if p['correct'])
		class_total = len(class_preds)
		class_acc = class_correct / class_total * 100 if class_total > 0 else 0
		
		print(f"{class_name}:")
		print(f"  Correct: {class_correct}/{class_total} = {class_acc:.2f}%")
		
		# Confusion matrix for this class
		pred_breakdown = defaultdict(int)
		for p in class_preds:
			pred_breakdown[p['predicted']] += 1
		print(f"  Predicted as: {dict(pred_breakdown)}")
	
	# Full confusion matrix
	print("\nConfusion Matrix:")
	all_classes = sorted(set(results.keys()))
	
	# Header
	print("True \\ Pred", end="")
	for cls in all_classes:
		print(f"\t{cls}", end="")
	print()
	
	# Rows
	for true_cls in all_classes:
		print(f"{true_cls}", end="")
		for pred_cls in all_classes:
			count = sum(1 for p in results[true_cls] 
			           if p['predicted'] == pred_cls)
			print(f"\t\t{count}", end="")
		print()


if __name__ == "__main__":
	main()
