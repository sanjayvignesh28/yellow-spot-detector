import cv2
import sys
from utils.gradcam import predict_and_explain

img_path = sys.argv[1] if len(sys.argv) > 1 else "dataset/test/mild/mild_test_0000.jpg"

result = predict_and_explain(img_path)

print(f"\nPrediction  : {result['class'].upper()}")
print(f"Confidence  : {result['confidence']:.2f}%")
print(f"Status      : {result['treatment']['status']}")
print(f"Action      : {result['treatment']['action']}")
print("\nTreatment Tips:")
for tip in result['treatment']['tips']:
    print(f"  - {tip}")

cv2.imwrite("original.jpg", result['original'])
cv2.imwrite("heatmap.jpg",  result['heatmap'])
print("\nSaved: original.jpg and heatmap.jpg")