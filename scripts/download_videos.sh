#!/bin/sh
# Download the six Pexels clips into data/videos/<clip>/<id>.mp4 (original files, about 380 MB).
# Pexels refuses requests without a browser user agent.
set -e
UA="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
dl() {
  mkdir -p "data/videos/$1"
  [ -s "data/videos/$1/$2.mp4" ] || curl -L --fail -A "$UA" -o "data/videos/$1/$2.mp4" "https://www.pexels.com/download/video/$2/"
  echo "ok $1"
}
dl train_A 8968356
dl train_B 5382494
dl train_C 8457857
dl train_D 3405804
dl eval 32179597
dl eval_far 5356780   # extra clip for the 200-400 m band
