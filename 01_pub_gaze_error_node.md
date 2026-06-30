# prototype_2.1 - gaze_error_node 기준 2DOF 시선 기반 카메라 제어 흐름

## 1. Flow
```text
PiCamera 영상 스트리밍
  -> 노트북 화면에 로봇 시야 표시
  -> 사용자가 그 화면을 봄
  -> 노트북 웹캠으로 사용자 시선 추정
  -> gaze_error_node.py 기준으로 /gaze_error 계산
  -> 라즈베리파이 쪽 필터/서보 노드가 수신
  -> 2DOF pan/tilt 카메라 방향 변경
```

최종 실험에서 제어 대상은 3DOF가 아니라 2DOF이다. 즉 좌우 pan과 상하 tilt 두 축만 사용한다.

## 2. pub_gaze_error_node의 목적

`pub_gaze_error_node`은 사용자의 시선을 이용해 라즈베리파이에 연결된 카메라 방향을 제어하기 위한 실험 버전이다.

사용자는 노트북 화면에 표시된 PiCamera 영상을 본다. 노트북 웹캠은 사용자의 얼굴과 눈을 촬영하고, MediaPipe 기반 홍채 추적으로 사용자가 화면의 어느 위치를 보고 있는지 추정한다. 이 시선 위치가 화면 중앙에서 얼마나 벗어났는지를 `gaze_error`로 계산한다.

계산된 `/gaze_error`는 ROS 2 토픽으로 발행되고, 라즈베리파이 쪽 코드가 이 값을 받아 2DOF pan/tilt 서보모터 제어값으로 바꾼다.

## 3. 전체 시스템 흐름

전체 시스템은 노트북과 라즈베리파이가 역할을 나눠 가진다.

```text
[Raspberry Pi]
PiCamera
  -> picamera.py
  -> Flask MJPEG streaming
  -> http://Pi_IP:8000/video_feed

[Laptop]
PiCamera stream 수신
  -> 화면에 로봇 시야 표시
  -> 사용자가 화면을 바라봄
  -> 노트북 웹캠으로 얼굴/홍채 추적
  -> gaze_error_node.py 기준으로 시선 오차 계산
  -> ROS 2 publish: /gaze_error

[Raspberry Pi / ROS 2]
/gaze_error subscribe
  -> sub_gaze_error_node.py
  -> Butterworth Low Pass Filter
  -> publish: /gaze_error_cmd
  -> servo_node.py
  -> PCA9685
  -> 2DOF pan/tilt servo
  -> PiCamera 방향 변경
```

이 구조에서 PiCamera는 사용자의 눈을 추적하지 않는다. PiCamera는 로봇이 보는 장면을 노트북에 보내는 역할만 한다. 사용자의 시선 추적은 노트북 웹캠이 담당한다.

## 4. gaze_error_node.py는 무엇인가

`gaze_error_node.py`는 이 프로젝트에서 가장 기본이 되는 시선 오차 계산 노드이다.

이 파일의 역할은 노트북 웹캠으로 사용자의 얼굴과 홍채를 추적하고, 사용자가 화면 중앙에서 어느 방향으로 얼마나 벗어난 곳을 보고 있는지 계산한 뒤 `/gaze_error` 토픽으로 발행하는 것이다.

핵심 흐름은 다음과 같다.

```text
노트북 웹캠 프레임 입력
  -> MediaPipe face landmark 처리
  -> 왼쪽/오른쪽 홍채 중심 계산
  -> 양쪽 홍채 중심 평균으로 현재 gaze 입력 생성
  -> 5점 캘리브레이션
  -> 홍채 좌표를 화면 픽셀 좌표로 변환
  -> 화면 중앙과 비교
  -> ex, ey, magnitude 계산
  -> smoothing
  -> /gaze_error publish
```

`gaze_error_node.py`가 발행하는 메시지는 `geometry_msgs/msg/Vector3`이다.

```text
msg.x = ex
msg.y = ey
msg.z = sqrt(ex^2 + ey^2)
```

여기서 `ex`와 `ey`는 화면 중앙 기준 오차이다.

- `ex > 0`: 사용자가 화면 중앙보다 오른쪽을 보고 있음
- `ex < 0`: 사용자가 화면 중앙보다 왼쪽을 보고 있음
- `ey > 0`: 사용자가 화면 중앙보다 아래쪽을 보고 있음
- `ey < 0`: 사용자가 화면 중앙보다 위쪽을 보고 있음

즉 `gaze_error_node.py`는 라즈베리파이 서보를 직접 움직이는 코드가 아니라, 서보 제어의 입력이 되는 `/gaze_error`를 만드는 노드이다.

## 5. pub_gaze_error_node.py는 무엇인가

`pub_gaze_error_node.py`는 `gaze_error_node.py`의 시선 오차 계산 로직을 바탕으로, pub_gaze_error_node 실험에 맞게 PiCamera 스트림 화면까지 함께 다루도록 확장한 노드이다.

이 파일은 입력을 두 개로 나눈다.

- `gaze_source`: 노트북 웹캠이다. 사용자의 얼굴과 눈을 추적한다.
- `view_source`: 라즈베리파이 PiCamera 스트림이다. 사용자가 보는 로봇 시야 화면이다.

실행하면 먼저 노트북 웹캠 화면으로 5점 캘리브레이션을 수행한다. 캘리브레이션이 끝나면 웹캠 창은 닫히고, 이후에는 PiCamera 스트림 화면만 표시된다. 하지만 노트북 웹캠은 백그라운드에서 계속 실행되며 사용자의 시선을 추정한다.

실행 중 흐름은 다음과 같다.

```text
노트북 웹캠
  -> 사용자 gaze 추정
  -> 화면 좌표로 변환
  -> PiCamera 화면 중심과 비교
  -> /gaze_error publish

PiCamera stream
  -> 노트북 화면에 표시
  -> 중심점, gaze 위치, 이동 안내 overlay 표시
```

따라서 정리하면 다음과 같다.

```text
gaze_error_node.py
  -> 시선 오차 계산의 기준 코드
  -> /gaze_error 발행 검증용 기본 노드

pub_gaze_error_node.py
  -> pub_gaze_error_node용 확장 노드
  -> 노트북 gaze tracking + PiCamera stream 표시
  -> /gaze_error 발행 + 수동 이동 안내
```

## 6. 라즈베리파이 쪽 코드의 위치

라즈베리파이 쪽 코드는 크게 세 역할이다.

```text
picamera.py
  -> PiCamera 영상 스트리밍
  -> 노트북에서 http://Pi_IP:8000/video_feed 로 수신

sub_gaze_error_node.py
  -> /gaze_error subscribe
  -> Butterworth Low Pass Filter
  -> /gaze_error_cmd publish

servo_node.py
  -> /gaze_error_cmd subscribe
  -> PCA9685로 pan/tilt servo 제어
```

현재 워크스페이스의 Python 코드에는 `gaze_error_node.py`와 `pub_gaze_error_node.py`가 있고, 라즈베리파이 쪽 `picamera.py`, `sub_gaze_error_node.py`, `servo_node.py`는 01~04 문서에서 시스템 구성 요소로 설명되어 있다.

## 7. 최종 2DOF 실험 흐름

최종 실험은 다음 흐름을 목표로 한다.

```text
1. Raspberry Pi에서 picamera.py 실행
2. PiCamera 영상이 /video_feed로 스트리밍됨
3. 노트북에서 gaze_error_node.py 계열 노드 실행
4. 사용자가 PiCamera 영상을 바라봄
5. 노트북 웹캠이 사용자의 gaze를 추정함
6. 화면 중심 대비 ex, ey 계산
7. /gaze_error 발행
8. Raspberry Pi의 sub_gaze_error_node.py가 /gaze_error 수신
9. Butterworth 필터 후 /gaze_error_cmd 발행
10. servo_node.py가 /gaze_error_cmd 수신
11. pan/tilt 2DOF 서보 각도 업데이트
12. PiCamera 방향이 바뀜
13. 바뀐 PiCamera 영상이 다시 노트북 화면에 표시됨
```

이 흐름이 반복되면 사용자의 시선, 로봇 카메라 영상, 2DOF 서보 제어가 하나의 폐루프를 이룬다.

## 8. 실행 기준

현재 `setup.py`에는 `pub_gaze_error_node`가 ROS 2 console script로 등록되어 있다.

```bash
ros2 run vitamin_d pub_gaze_error_node -- --view-video http://192.168.137.149:8000/video_feed --print-error
```

`gaze_error_node.py`는 기본 gaze error 계산을 직접 확인할 때 사용할 수 있다.

```bash
python /home/gnoes_/vitamin_d_ws/src/vitamin_d/vitamin_d/gaze_error_node.py --print-error
```

이름 기준은 다음처럼 정리한다.

```text
기준 시선 오차 계산 코드: gaze_error_node.py
pub_gaze_error_node 실행용 확장 코드: pub_gaze_error_node.py
예전 문서의 manual_gaze_error_node.py: 현재 코드명으로는 pub_gaze_error_node.py에 해당
```

## 9. 최종 정리

`gaze_error_node.py`는 사용자의 시선을 화면 중앙 기준 오차로 바꾸는 핵심 기준 코드이다. 이 노드가 만드는 `/gaze_error`가 전체 시스템의 출발점이다.

`pub_gaze_error_node.py`는 pub_gaze_error_node 실험에서 PiCamera 스트림을 함께 보면서 `/gaze_error`를 발행하고, 수동 이동 안내까지 보여주기 위해 만든 확장 코드이다.

전체 시스템 관점에서는 라즈베리파이의 `picamera.py`가 로봇 시야를 노트북으로 보내고, 노트북의 gaze tracking 노드가 사용자의 시선을 `/gaze_error`로 바꾸며, 라즈베리파이의 필터/서보 노드가 이 값을 받아 2DOF pan/tilt 카메라 방향을 제어한다.
