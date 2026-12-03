"""Unexecuted integration template: local pinned VLM snapshot and image only."""
import argparse
from pathlib import Path

def main():
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    p=argparse.ArgumentParser(); p.add_argument('snapshot',type=Path); p.add_argument('image',type=Path); args=p.parse_args()
    if not args.snapshot.is_dir(): raise ValueError('approved local snapshot required')
    if not torch.cuda.is_available(): raise RuntimeError('GPU required for this track')
    proc=AutoProcessor.from_pretrained(args.snapshot,local_files_only=True)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(args.snapshot,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    with Image.open(args.image) as im:
        if im.width*im.height>16_000_000: raise ValueError('image pixel budget exceeded')
        image=im.convert('RGB')
    msg=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':'Transcribe the upper-left cell. If unreadable, say REVIEW.'}]}]
    inputs=proc.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda')
    with torch.inference_mode(): out=model.generate(**inputs,max_new_tokens=32,do_sample=False)
    print('input sequence length:',inputs.input_ids.shape[-1]); print('image grid:',inputs.get('image_grid_thw'))
    print(proc.batch_decode(out[:,inputs.input_ids.shape[-1]:],skip_special_tokens=True))
if __name__=='__main__': main()
