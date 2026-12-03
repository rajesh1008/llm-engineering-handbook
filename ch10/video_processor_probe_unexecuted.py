"""Optional unexecuted integration; use a trusted local clip and pinned revision."""
import argparse
from transformers import AutoVideoProcessor


def main():
    p = argparse.ArgumentParser()
    p.add_argument('video'); p.add_argument('--revision', required=True)
    a = p.parse_args()
    processor = AutoVideoProcessor.from_pretrained(
        'llava-hf/llava-onevision-qwen2-0.5b-ov-hf', revision=a.revision,
        trust_remote_code=False)
    batch = processor(videos=[a.video], do_sample_frames=True,
                      num_frames=12, return_metadata=True, return_tensors='pt')
    print(batch.keys()); print(batch['video_metadata'])

if __name__ == '__main__':
    main()
