"""Optional detection-only probe; not executed in CP-0011. Local weights required."""
import argparse, json

def main():
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, TableTransformerForObjectDetection
    p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('checkpoint');p.add_argument('--device',default='cpu');a=p.parse_args()
    with Image.open(a.image) as source:
        if source.width*source.height > 10_000_000: raise ValueError('pixel budget exceeded')
        image=source.convert('RGB')
    processor=AutoImageProcessor.from_pretrained(a.checkpoint,local_files_only=True)
    model=TableTransformerForObjectDetection.from_pretrained(a.checkpoint,local_files_only=True).to(a.device).eval()
    inputs=processor(images=image,return_tensors='pt').to(a.device)
    with torch.inference_mode(): out=model(**inputs)
    sizes=torch.tensor([[image.height,image.width]],device=a.device)
    result=processor.post_process_object_detection(out,threshold=0.5,target_sizes=sizes)[0]
    print(json.dumps([{'label':model.config.id2label[int(label)],'score':float(score),'box':box.tolist()} for label,score,box in zip(result['labels'],result['scores'],result['boxes'])],indent=2))
if __name__=='__main__': main()
