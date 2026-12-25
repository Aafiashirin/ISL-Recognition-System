# ISL Dataset Attributions & Licenses

This project uses publicly available Indian Sign Language datasets.
All original attribution, DOI, and license terms are preserved below.

## 1. RealSign ISL Alphabet Dataset
- **Source:** https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset
- **License:** CC0-1.0 (Public Domain)
- **Contents:** 26 ISL alphabet classes (A-Z) contributed by 4 signers across varied lighting, backgrounds, and skin tones, plus reference `Letters/` images.
- **Status:** available

## 2. Emergency ISL Hand Gesture Video Dataset
- **Authors:** Adithya V. and Rajesh R.
- **Source:** https://data.mendeley.com/datasets/2vfdm42337/1
- **DOI:** `10.17632/2vfdm42337.1`
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Contents:** Cropped video sequences of emergency ISL words (`accident`, `call`, `doctor`, `help`, `hot`, `lose`, `pain`, `thief`) recorded from 26 individuals (2 samples each).
- **Status:** available (downloaded: accident, call, doctor, help, hot, lose, pain, thief)

## 3. Ayesha Hannure ISL Alphabet Dataset (Optional Supplement)
- **Source:** https://github.com/ayesha-hannure/Indian-Sign-Language-dataset
- **License:** Apache-2.0
- **Contents:** ~12,700 images covering 26 ISL alphabets (A-Z).
- **Status:** skipped

## 4. Sign Dictionary ISL Words Video (HuggingFace) — Intentionally Skipped
- **Source:** https://huggingface.co/datasets/suneetpaul/sign-dictionary-isl-words-video (origin: `bridgeconn/sign-dictionary-isl`)
- **License:** CC BY-SA 4.0
- **Reason skipped:** Total download size is ~7.1 GB across 7 WebDataset shards (`shard_00001..00007-train.tar`) with only ~1 video per gloss (3,077 glosses), which is insufficient samples per class for training a supervised classifier.
