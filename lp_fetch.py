# -*- coding: utf-8 -*-
"""
광해(빛공해) 지도 받아 오기 — GitHub Actions에서 한 달에 한 번 실행
=====================================================================
하는 일
  1) David Lorenz의 'Light Pollution Atlas'(누구나 받을 수 있게 공개된 광해 지도)에서
     아시아 지도(AsiaYYYY.png)를 받음  ← 가장 최근 해부터 차례로 찾아봄
  2) 한반도 부분만 잘라냄 (위도 32~39°, 경도 124~132°)
  3) 웹 지도(구글·오픈스트리트맵과 같은 '웹 메르카토르' 좌표)에 딱 맞게 위아래를 펴서 저장
       → lightpollution/korea.png   (학급 웹앱 지도 위에 겹쳐 보여 줄 그림)
  4) 그림에 쓰인 색마다 '광해 구역'(0, 1a, 1b, 2a … 7b)을 정해서 저장
       → lightpollution/korea.json  (웹앱이 누른 곳의 색을 읽고 구역·밝기를 알려 줄 때 씀)

자료 출처 (웹앱 맨 아래에 표시함)
  David Lorenz, Light Pollution Atlas (https://djlorenz.github.io/astronomy/lp/)
  - 위성 자료: NOAA VIIRS, Colorado School of Mines Earth Observation Group
  - 만든 분의 부탁: 이 지도를 '보틀 등급'과 같은 것처럼 쓰지 말 것 → 웹앱도 '광해 구역'으로만 표시

필요한 것: pip install requests pillow numpy
"""

import colorsys          # 색(RGB) → 색상·채도·밝기(HSV)로 바꾸기
import datetime          # 오늘 날짜·올해 연도
import io                # 받은 그림을 파일로 저장하지 않고 바로 열기
import json              # korea.json 쓰기
import math              # 웹 메르카토르 계산 (tan, log, atan, exp)
import os                # 폴더 만들기
import sys               # 실패하면 오류 번호로 끝내기

import numpy as np       # 큰 그림을 빠르게 자르고 펴기
import requests          # 인터넷에서 그림 받기
from PIL import Image    # 그림 열고 저장하기

# 아주 큰 그림(가로 14400칸)을 열 수 있게 Pillow의 '너무 큰 그림 막기'를 끔 (믿을 수 있는 출처라서 괜찮음)
Image.MAX_IMAGE_PIXELS = None

# ---------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------
BASE = "https://djlorenz.github.io/astronomy/lp{y}/Asia{y}.png"   # 연도별 아시아 지도 주소
ASIA = {"north": 75.0, "south": 5.0, "west": 60.0, "east": 180.0}  # 아시아 지도가 덮는 범위 (만든 분 안내)
CROP = {"north": 39.0, "south": 32.0, "west": 124.0, "east": 132.0}  # 잘라낼 한반도 범위 (제주·울릉도·독도 포함)
OUT_DIR = "lightpollution"                                         # 결과 폴더 (GitHub Pages로 공개됨)


def find_latest():
    """올해부터 거슬러 올라가며 있는 지도를 찾아 (연도, 주소, 그림 바이트)를 돌려줌"""
    this_year = datetime.date.today().year
    for y in range(this_year, this_year - 6, -1):
        url = BASE.format(y=y)
        try:
            r = requests.get(url, timeout=180)
        except requests.RequestException as e:
            print(f"  {y}년: 받기 실패 ({e})")
            continue
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
            print(f"  {y}년 지도를 찾았어요: {url} ({len(r.content) / 1e6:.1f} MB)")
            return y, url, r.content
        print(f"  {y}년: 없음 (응답 {r.status_code})")
    return None, None, None


def crop_and_reproject(img):
    """아시아 지도(위도·경도 격자)에서 한반도를 잘라 웹 메르카토르 좌표로 펴서 돌려줌 (numpy 배열)"""
    W, H = img.size
    # 1칸이 몇 도인지 (그림 크기에서 계산 → 해상도가 바뀌어도 맞게 동작)
    dx = (ASIA["east"] - ASIA["west"]) / W
    dy = (ASIA["north"] - ASIA["south"]) / H
    # 한반도에 해당하는 칸 범위 (조금 넉넉하게 잘라서 위아래 펼 때 모자라지 않게)
    x0 = int(math.floor((CROP["west"] - ASIA["west"]) / dx))
    x1 = int(math.ceil((CROP["east"] - ASIA["west"]) / dx))
    y0 = int(math.floor((ASIA["north"] - CROP["north"]) / dy)) - 2
    y1 = int(math.ceil((ASIA["north"] - CROP["south"]) / dy)) + 2
    part = np.asarray(img.crop((x0, y0, x1, y1)).convert("RGB"))   # 잘라낸 부분만 배열로 (메모리 절약)
    out_w = x1 - x0                                                 # 가로는 원래 해상도 그대로

    # 웹 메르카토르: 위도 → 세로 위치 y = ln(tan(45° + 위도/2))
    def merc(lat):
        return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))

    px_per_rad = out_w / math.radians(CROP["east"] - CROP["west"])  # 가로와 같은 비율로 세로를 맞춤
    yN, yS = merc(CROP["north"]), merc(CROP["south"])
    out_h = int(round((yN - yS) * px_per_rad))
    # 결과 그림의 각 줄이 어느 위도인지 → 원래 그림의 몇째 줄인지 (가장 가까운 줄을 씀: 색이 섞이지 않게)
    rows = np.arange(out_h) + 0.5
    ym = yN - rows / px_per_rad
    lat = np.degrees(2 * np.arctan(np.exp(ym)) - math.pi / 2)
    src = np.floor((ASIA["north"] - lat) / dy).astype(int) - y0
    src = np.clip(src, 0, part.shape[0] - 1)
    return part[src, :, :], out_w, out_h


def classify(colors):
    """그림에 쓰인 색들 → 광해 구역 이름 ('0', '1a', '1b', … '7b', 그보다 밝으면 '8')
    색의 '색상'으로 구역 숫자를, 같은 색상 안의 '어둡고 밝음'으로 a·b를 정함
      0 검정 · 1 회색 · 2 파랑 · 3 초록 · 4 노랑 · 5 주황 · 6 빨강 · 7 옅은 회색~흰색 (그보다 밝은 곳은 8)
    """
    groups = {}   # 구역 숫자 → [(밝기, 색)]
    zone = {}
    for c in colors:
        r, g, b = [v / 255 for v in c]
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        hue = h * 360
        if v < 0.10:
            zone[c] = "0"; continue                 # 거의 검정 = 인공 빛이 아주 적음
        if s < 0.20:                                # 회색 계열: 어두운 회색은 1, 아주 밝은 회색·흰색은 7
            key = "1" if v < 0.55 else "7"
        elif 190 <= hue < 270: key = "2"            # 파랑
        elif 75 <= hue < 190:  key = "3"            # 초록
        elif 45 <= hue < 75:   key = "4"            # 노랑
        elif 18 <= hue < 45:   key = "5"            # 주황
        elif hue < 18 or hue >= 330: key = "6"      # 빨강
        else: key = "8"                             # 보라·분홍 = 가장 밝은 곳(확장 색)
        groups.setdefault(key, []).append((v, c))
    # 같은 숫자 안에서는 어두운 쪽이 a, 밝은 쪽이 b (밝기가 가장 크게 벌어지는 곳에서 나눔)
    for key, lst in groups.items():
        lst.sort()
        if key == "8" or len(lst) == 1:
            for _, c in lst:
                zone[c] = key if key == "8" else key + "a"
            continue
        gaps = [lst[i + 1][0] - lst[i][0] for i in range(len(lst) - 1)]
        cut = gaps.index(max(gaps)) + 1
        for i, (_, c) in enumerate(lst):
            zone[c] = key + ("a" if i < cut else "b")
    return zone


def main():
    print("광해 지도 받기 시작")
    year, url, data = find_latest()
    if not data:
        print("지도를 찾지 못했어요. 주소가 바뀌었는지 https://djlorenz.github.io/astronomy/lp/ 를 확인해 주세요.")
        sys.exit(1)
    img = Image.open(io.BytesIO(data))
    print(f"  원본 크기: {img.size[0]} x {img.size[1]}")
    arr, w, h = crop_and_reproject(img)
    print(f"  한반도 그림: {w} x {h}")

    # 쓰인 색과 그 칸 수 세기 (그림이 깔끔한 색 몇 가지로만 되어 있음)
    flat = arr.reshape(-1, 3)
    uniq, counts = np.unique(flat, axis=0, return_counts=True)
    order = np.argsort(-counts)
    # 아주 적게 쓰인 색(경계의 잡티)만 빼고 구역을 정함
    #   (도심 한가운데의 가장 밝은 색은 몇 칸뿐일 수 있어서 3칸 이상이면 넣음)
    main_colors = [tuple(int(v) for v in uniq[i]) for i in order if counts[i] >= 3][:80]
    zones = classify(main_colors)
    palette = [{"rgb": list(c), "zone": zones[c], "count": int(counts[i])}
               for i in order for c in [tuple(int(v) for v in uniq[i])] if c in zones]
    # 기록 (Actions 실행 화면에서 볼 수 있게): 색 → 구역
    print("  색 → 광해 구역")
    for p in palette:
        print(f"    {p['rgb']} → {p['zone']:>3}  ({p['count']}칸)")

    os.makedirs(OUT_DIR, exist_ok=True)
    Image.fromarray(arr, "RGB").save(os.path.join(OUT_DIR, "korea.png"), optimize=True)
    meta = {
        "source": f"David Lorenz, Light Pollution Atlas {year}",
        "sourceUrl": "https://djlorenz.github.io/astronomy/lp/",
        "image": url,
        "year": year,
        "bounds": CROP,
        "projection": "webmercator",
        "width": w, "height": h,
        "palette": palette,
        "fetched": datetime.date.today().isoformat(),
    }
    with open(os.path.join(OUT_DIR, "korea.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, separators=(",", ":"))
    size_kb = os.path.getsize(os.path.join(OUT_DIR, "korea.png")) / 1024
    print(f"저장했어요: {OUT_DIR}/korea.png ({size_kb:.0f} KB), {OUT_DIR}/korea.json")


if __name__ == "__main__":
    main()
