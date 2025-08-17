# pytorch-a3c (Gymnasium fork) — unofficial

This is an **unofficial fork** of [ikostrikov/pytorch-a3c](https://github.com/ikostrikov/pytorch-a3c).
It updates the project to **Gymnasium 1.2.0** (ALE/Pong-v5, `render_mode="rgb_array"`, `RecordVideo`), 
and refreshes dependencies and docs.

- Original author: Ivan Kostrikov and contributors
- License: Same as upstream (see `LICENSE`)
- Major changes in this fork:
  - Migrate Gym → Gymnasium 1.2.0
  - ALE env IDs to `ALE/Pong-v5`
  - Enable `RecordVideo` on evaluation
  - Update `requirements.txt` + reproducible instructions

## Install
sudo apt-get update
sudo apt-get install -y libgl1 libglib2.0-0
sudo apt-get install -y ffmpeg
sudo apt-get install -y python3.10-venv
python -m venv gymnasium-env
source ./gymnasium-env/bin/activate
git clone https://github.com/M-labo/pytorch-a3c-gymnasium
cd pytorch-a3c-gymnasium
pip install -r requirements.txt

## Usage
```bash
# Works only wih Python 3.
python3 main.py
```

This code runs evaluation in a separate thread in addition to 16 processes.
By default, an MP4 video is saved to the ./videos directory every fifth evaluation.
![ALE/Pong-v5](images/PongVideo.png)

## Results

With 16 processes, training on ALE/Pong-v5 takes more than several hours to converge.