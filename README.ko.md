<p align="center"><img src="assets/hero.ko.png" alt="영상 전환 10개, 전부 1080p 프레임당 60ms 미만 (실측)" width="100%"></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-191919?style=flat-square" alt="MIT"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-338ced?style=flat-square" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/tests-71_passing-00a888?style=flat-square" alt="테스트 71개 통과">
  <img src="https://img.shields.io/badge/10_transitions-%3C60_ms_%2F_1080p_frame-e76624?style=flat-square" alt="1080p 프레임당 60ms 미만">
</p>

<h1 align="center">⚡ 영상 전환 10개,<br>전부 1080p 프레임당 60ms 미만이에요.</h1>

<h3 align="center">numpy / OpenCV 프레임 위에서 돌아가는 전환, 이징, 키네틱 타이포, 색보정 모음이에요. 엔진도 GPU도 필요 없어요.<br>1920x1080에서 효과마다 30번 호출한 중앙값이고, Ryzen 9 7950X3D에서 쟀어요.</h3>

<br>

<table align="center"><tr>
<td align="center" width="33%"><h2>⚡ 10 ms</h2><b>전환 중앙값 (1080p 프레임당)</b><br><sub>가장 느린 것: <code>zoom_through</code> 58.5 ms</sub></td>
<td align="center" width="33%"><h2>🏁 10개 중 6개</h2><b>60fps 예산(16.7ms) 안에 들어와요</b><br><sub>나머지 4개는 18–59ms, 17fps 이상</sub></td>
<td align="center" width="33%"><h2>🎨 0.5–0.6 초</h2><b>색보정 한 룩의 프레임당 시간</b><br><sub>느린 쪽이에요 (룩 3개 측정)</sub></td>
</tr></table>

<p align="center"><a href="#-설치">🚀 설치</a> · <a href="#-결과">📊 결과</a> · <a href="#%EF%B8%8F-동작-방식">⚙️ 동작 방식</a> · <a href="#-직접-재보기">🔬 직접 재보기</a> · <a href="README.md">🇺🇸 English</a></p>

<p align="center"><img src="assets/results.ko.png" alt="1920x1080에서 효과 20개의 프레임당 시간, 로그 눈금" width="100%"></p>

<p align="center"><img src="assets/demo.gif" alt="코드로 그린 두 프레임 사이에서 전환 10개가 동시에 도는 모습" width="100%"></p>

<p align="center"><sub>코드로 그린 두 프레임 위에서 전환 10개를 한꺼번에 보여 줘요. <code>python examples/demo.py</code>로 다시 만들 수 있어요.</sub></p>

## 🙋 처음이라면

영상 편집기에는 두 클립 사이를 넘기는 효과, 글자가 한 자씩 날아 들어오는 텍스트, "영화 같은 느낌"을 내는 색보정이 있어요. `numpy-vfx`는 이런 효과를 평범한 파이썬 함수로 줘요. 영상 편집기나 그래픽카드 없이, 스크립트에서 어떤 사진이나 영상 프레임에도 쓸 수 있어요. 자동으로 쇼츠를 만들거나 설명 영상을 만들거나 여러 영상을 한꺼번에 처리하는 것처럼, 코드로 영상을 만드는 사람에게 맞아요. 대표 숫자 "1080p 프레임당 60 ms 미만"은 속도예요. 풀HD 크기의 전환 그림 한 장을 만드는 데 약 17분의 1초도 안 걸린다는 뜻이에요. 영상은 1초에 24~60장을 보여 주니까 시간이 짧을수록 영상 전체를 더 빨리 만들 수 있어요.

### 📖 용어 풀이

- **numpy / OpenCV**: 사진을 숫자 격자로 다루게 해 주는 무료 파이썬 라이브러리 두 가지예요.
- **프레임**: 영상의 그림 한 장이에요. 영상은 프레임을 빠르게 이어서 보여 줘요.
- **전환(transition)**: 한 클립이나 그림에서 다음으로 넘어가는 효과예요. 밀기나 확대 같은 거예요.
- **`p`(진행도)**: 전환이 얼마나 진행됐는지 0에서 1로 나타내는 숫자예요. 0이면 첫 그림, 1이면 두 번째 그림이에요.
- **1080p / 1920x1080**: 풀HD 화면 크기예요. 가로 1920점, 세로 1080점이에요.
- **ms(밀리초) / fps**: 1000분의 1초, 그리고 초당 프레임 수예요.
- **60 fps 예산(16.7 ms)**: 1초에 60장으로 부드럽게 재생하려면 그림 한 장을 약 16.7 ms 안에 만들어야 해요.
- **중앙값 / 워밍업**: 여러 번 잰 값의 가운데 값이에요. 워밍업은 결과에 넣지 않는 연습 실행이에요.
- **이징(easing)**: 움직임이 일정한 속도가 아니라 부드럽게 시작하고 끝나게 하는 방법이에요.
- **키네틱 타이포**: 움직이는 글자예요. 예를 들어 글자가 한 자씩 서서히 나타나요.
- **색보정 / 룩 / LUT(`.cube`)**: 분위기를 위해 영상의 색을 바꾸는 거예요. 청록과 주황 같은 거예요. LUT는 그런 룩을 빠르게 적용하도록 저장한 표예요.
- **비네트 / 그레인 / 블룸 / 헐레이션**: 모서리를 어둡게 하기, 필름 같은 잡티, 밝은 곳 주변의 부드러운 번짐, 하이라이트 둘레의 붉은 번짐이에요.
- **BGR**: OpenCV가 색을 저장하는 순서예요. 파랑, 초록, 빨강 순서로, 보통 생각하는 것과 거꾸로예요.
- **uint8 / float32**: 색마다 숫자를 저장하는 두 방식이에요. 0~255의 정수, 또는 0~1의 소수예요.
- **GPU / GLSL / 셰이더 / OpenGL**: 그래픽카드와 그 위에서 도는 작은 프로그램이에요. 선택 기능인 GLSL 실행기 말고는 필요 없어요.
- **깊이 맵 / 재조명 / 레이 마칭**: 점마다 얼마나 먼지 보여 주는 그림이에요. 평면 그림에 새 빛과 그림자를 더할 때 써요.
- **모션 블러 / 서브프레임**: 움직이는 물체의 번짐이에요. 서브프레임은 한 프레임을 그리려고 그 안에서 더 잘게 나눈 단계예요.
- **얼굴 검출기(YuNet) / ONNX**: 얼굴을 찾아 흐리게 할 수 있게 해 주는 작은 AI 모델이에요. `.onnx` 파일이 그 모델이에요.
- **ffmpeg**: 영상 파일을 읽고 쓰는 무료 프로그램이에요.
- **Pillow / CJK**: 파이썬 그림 라이브러리, 그리고 한·중·일 글자를 뜻해요.
- **pytest**: 자동 검사를 실행하는 도구예요.

## 전후 비교

<p align="center"><img src="assets/before-after.ko.png" alt="Before and after" width="100%"></p>

왼쪽은 코드로 그린 프레임 원본이에요. 오른쪽은 같은 프레임을 `npvfx.grade.apply(frame, "teal_orange")`에 통과시킨 결과로, 스플릿 톤 보정과 비네팅, 약한 필름 그레인이 들어가요. `python analysis/before_after.py`로 만들었어요.

## 🤔 왜 만들었나요

영상 효과 코드는 대개 편집기나 셰이더 파이프라인 안에 갇혀 있어요. 여기 있는 건 그냥 함수예요. numpy 프레임 두 장과 진행도 `p`를 주면 프레임 한 장이 나와요. 스크립트, 노트북, 렌더 루프 어디서든 쓰고, 프레임당 비용도 표로 바로 읽을 수 있어요.

| 모듈 | 하는 일 |
|---|---|
| `npvfx.motion` | 이징 곡선(CSS 베지어, back, bounce, elastic 등), 스프링, 키프레임, 스태거, 박자·프레임 도우미, 카메라 흔들림·펀치·손떨림. 순수 파이썬이에요. |
| `npvfx.transitions` | 두 프레임 전환: `whip`, `zoom_through`, `spin`, `iris`, `flood`, `wipe`, `blur_dissolve`, `glitch`, `blinds`, `leak`, 그리고 `flash`, 흔들리는 3D 글자, 손으로 그린 선. |
| `npvfx.cuts` | 컷을 움직임으로 가리는 전환: 줌 컷, 속도 램프, 박자 램프, 구멍 줌, 직소. 메모리 속 짧은 `Clip`에서 동작해요. |
| `npvfx.kinetic_type` | 글자별 텍스트 애니메이션(fade_up, scatter, scale_up, blur_in, typewriter, neon, glitch)과 서브프레임 모션 블러. |
| `npvfx.grade` | 리졸브식 색 노드(리프트/감마/게인, 콘트라스트, 바이브런스, 스플릿 톤, 색상별 채도, 블리치), 룩 8개, `.cube` LUT 내보내기. |
| `npvfx.anime_composite` | 애니 촬영 합성: 파라 그라디언트, 입사광, 빛줄기, 확산, 블룸, 헐레이션, 림 라이트, 바닥 그림자, 반사, 그레인. |
| `npvfx.relight` | 깊이 맵 기반 2D 재조명: 노말, 그림자, AO, 안개, 피사계 심도, 다층 분리. |
| `npvfx.face_blur` | OpenCV YuNet 검출기로 사진·영상 얼굴 모자이크(모델 파일은 직접 받아요). |
| `npvfx.gl_transitions` | moderngl 기반 GLSL 전환 실행기(오리지널 셰이더 3개 포함). |

## 🚀 설치

<p align="center"><img src="assets/terminal.gif" alt="python analysis/bench.py 와 pytest 실제 출력" width="88%"></p>

```bash
pip install numpy-vfx            # numpy, opencv-python, pillow
pip install "numpy-vfx[gl]"      # + GLSL 전환 실행기용 moderngl
```

저장소에서 바로 쓰려면 `pip install -e .` (또는 `PYTHONPATH=src`)를 쓰세요.

### 빠른 시작

```python
import cv2
from npvfx import transitions, motion

a, b = cv2.imread("a.png"), cv2.imread("b.png")            # BGR uint8, 크기 같아야 해요
for i in range(30):
    p = motion.EASE["in_out"](i / 29)
    cv2.imwrite(f"out_{i:02d}.png", transitions.whip(a, b, p, "left"))
```

두 프레임 전환은 모두 `p=0`에서 `a`, `p=1`에서 `b`를 돌려줘요.

```python
from npvfx.kinetic_type import Line, render_text, over
layer = render_text((1080, 1920), [Line("Hello", 120, font="path/to/Font.ttf")], t=0.5, mode="fade_up")
frame = over(background_float_bgr, layer)                  # 배경: float32 BGR 0..1
```

```python
from npvfx.grade import apply
graded = apply(frame_float_bgr, "film_2383")               # float32 BGR 0..1 입출력
```

### 규칙

- 프레임은 **BGR**(OpenCV 순서)이에요. 모듈마다 uint8인지 0..1 float인지 적어 뒀고, 16진 색은 RGB예요.
- `anime_composite` / `relight`의 길이는 프레임 높이 비율이라 해상도가 달라도 같게 보여요.
- `LOOKS`와 모듈 상수는 눈으로 맞춘 시작값이에요. 장면마다 고쳐 쓰세요.
- **글꼴**: 글자를 그리는 함수는 글꼴 파일 경로(`font=`)를 받아요. `None`이면 Pillow 기본 글꼴(한글 없음, Pillow 10.1 이상)이에요.
- **ffmpeg**는 `Clip.load`, 영상용 `grade.video` / `grade.frame_at`, `face_blur.blur_video`에서만 필요해요.

### 얼굴 모자이크: 모델 받기

`npvfx.face_blur`는 OpenCV YuNet 검출기를 쓰고 모델은 **포함하지 않아요**. OpenCV Zoo(<https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>)에서 `face_detection_yunet_2023mar.onnx`를 받고, 라이선스를 확인한 뒤 경로를 넘기세요.

```python
from npvfx.face_blur import blur_image
blur_image("in.jpg", "out.jpg", model_path="face_detection_yunet_2023mar.onnx", check="boxes.jpg")
```

YuNet은 정면 얼굴용이라 완전 옆모습, 숙인 얼굴, 약 15px 미만 얼굴은 놓칠 수 있어요. `check` 이미지를 보고 `extra=[(x, y, w, h)]`로 빠진 곳을 더하세요. 편의 도구일 뿐 익명화를 보장하지 않아요.

### GLSL 전환

```python
from npvfx.gl_transitions import GL
gl = GL(640, 360)                                          # OpenGL 3.3 컨텍스트 필요
out = gl.render("InkWipe", a_rgb, b_rgb, 0.5)              # RGB uint8 프레임
```

내장: `ZoomFlash`, `ShakeFlash`, `InkWipe`(오리지널, MIT). [gl-transitions](https://github.com/gl-transitions/gl-transitions) 셰이더를 쓰려면 직접 클론해서 `GL(w, h, shader_dir="...")`로 넘기세요. 셰이더는 포함하지 않아요.

### 테스트

```bash
pip install pytest
pytest
```

`moderngl`이나 OpenGL 컨텍스트가 없으면 GL 테스트는 건너뛰어요. YuNet 테스트는 `NPVFX_YUNET_MODEL`이 모델 파일을 가리킬 때만 돌아요.

## 📊 결과

코드로 그린 1920x1080 프레임(그라디언트, 도형, 글자)에서 효과마다 워밍업 3번 뒤 30번 호출한 중앙값이에요. 프로세스 하나, Ryzen 9 7950X3D(numpy 2.4.6, OpenCV 5.1.0, Python 3.12, Windows)에서 쟀어요. 전환은 `p = 0.5`, 색보정은 float32 `grade.apply`, 키네틱 타이포는 9글자 한 줄의 `render_text` + `over`예요.

- **전환: 1.1–58.5 ms.** 중앙값 10 ms. 10개 중 6개가 한 프레임씩 60fps 예산에 들어가요.
- **키네틱 타이포: 118.5–382 ms.** `neon`과 `blur_in`이 비싸요(블러가 더 들어가요).
- **색보정: 507.3–608.4 ms.** 30fps 영상 1초를 한 룩으로 돌리면 약 15–18초(계산값, 30 x ms)예요. 같은 1초의 전환은 길어야 1.8초예요.

**숫자 읽는 법.** 프레임당 시간은 낮을수록 좋아요. 60 fps로 부드럽게 재생하려면 프레임 하나를 16.7 ms 안에 만들어야 해요. 그보다 빠른 전환(여기서는 10개 중 6개)은 실시간으로도 쓸 수 있어요. 더 느린 것도 영상 파일을 만들 때는 괜찮고, 실시간만 안 돼요. 색보정은 프레임당 약 0.5초라서 30 fps 영상 1초에 15~18초가 들어요. 완성 영상을 만들 때는 괜찮지만 실시간 미리보기엔 너무 느려요. "영상 1초" 줄은 프레임 30장에 프레임당 시간을 곱한 값일 뿐이에요.

<table><tr>
<td width="50%"><img src="assets/fig1.ko.png" alt="그림 1 전환"><br><sub><b>그림 1</b> 전환 10개, 프레임당 1.1–58.5 ms.</sub></td>
<td width="50%"><img src="assets/fig2.ko.png" alt="그림 2 색보정"><br><sub><b>그림 2</b> 색보정 3개, 각각 약 0.5초.</sub></td>
</tr><tr>
<td><img src="assets/fig3.ko.png" alt="그림 3 키네틱 타이포"><br><sub><b>그림 3</b> 키네틱 타이포 7가지, 118.5–382 ms.</sub></td>
<td><img src="assets/fig4.ko.png" alt="그림 4 렌더 시간"><br><sub><b>그림 4</b> 30fps 영상 1초의 렌더 시간(계산값).</sub></td>
</tr></table>

## 🔬 직접 재보기

```bash
python analysis/bench.py                                  # analysis/results.json 생성
python assets/src/build.py && python assets/src/render.py  # 그림 다시 그리기 (playwright 필요)
```

## ⚙️ 동작 방식

- 전환은 `fn(a, b, p) -> frame` 꼴이고 `p`는 0에서 1이에요. 0이면 `a`, 1이면 `b`예요. 대부분 `cv2.warpAffine` / `cv2.remap` / 마스크 블렌딩 몇 번이라 밀리초 단위로 끝나요.
- `grade.apply`는 리졸브식 노드를 float32로 프레임 전체에 돌려요(블룸, 헐레이션, 그레인 포함). 비용은 픽셀 수와 노드 수에 비례해요. 픽셀 단위 부분은 `write_cube`로 `.cube` LUT에 구울 수 있어요.
- 키네틱 타이포는 글자마다 프리멀티플라이드 BGRA 스프라이트를 움직이고, 모션 블러를 위해 서브프레임 6개를 평균 내요. 이 배수가 주된 비용이에요.

## ⚠️ 한계

- 한 대의 PC에서만 쟀어요(16코어 CPU, OpenCV가 스레드를 여러 개 써요). 노트북은 더 느리니 `analysis/bench.py`로 직접 비교하세요.
- 실행마다 숫자가 조금 달라요. 만드는 동안 가장 느린 전환이 세 번 재서 43.1, 48.5, 58.5ms였어요. 정확한 값보다 "수십 ms"로 읽어 주세요.
- 전환은 `p = 0.5`에서만 쟀고, `glitch` / `iris` / `zoom_through`는 `p`와 내용에 따라 비용이 달라요.
- 색보정과 키네틱 타이포는 CPU 1080p에서 실시간이 아니에요. 선택 기능인 GLSL 실행기는 여기서 측정하지 않았어요.
- 벤치마크는 카메라 영상이 아니라 합성 프레임을 써요.

## ⭐ 도움이 됐다면

저장소에 별을 눌러 주시고, `analysis/results.json`을 이슈로 알려 주세요.

## 📄 라이선스

MIT, [LICENSE](LICENSE) 참고. YuNet 모델과 gl-transitions 셰이더는 각자 라이선스가 있어요(위 참고).
