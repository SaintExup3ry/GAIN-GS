# 3D Gaussian-level Instance 평가 사용법

## 0. 이 평가가 뭔가
학습된 3DGS 모델의 PLY에는 Gaussian마다 이산 instance id(`instance_id`)가 들어 있습니다.
이 평가는 그 **3D 점(Gaussian) 자체를 Replica GT mesh에 직접 대조**합니다. 2D로 렌더해서
비교하는 NVS 방식이 아니라, 각 Gaussian을 GT mesh의 가장 가까운 face에 붙여 그 face의
`object_id`를 GT 라벨로 삼습니다. 즉 "점 단위 3D instance segmentation" 평가입니다.

스크립트는 3개이고, **반드시 align 먼저 → 그 다음 metric** 순서로 돌아갑니다.

- `evaluation/eval3d_align.py` : 정렬(필수 선행). COLMAP 좌표 → Replica habitat-mesh 좌표 변환을 구해
  각 모델 폴더에 `eval3d/align.json`을 **저장**합니다.
- `evaluation/eval3d_acc_chamfer.py` : per-point 정확도 + per-instance Chamfer 거리.
- `evaluation/eval_gaussian3d.py` : Hungarian 매칭 기반 mIoU / Acc / PQ (단일 scene).
  7개 scene을 한 번에 도는 배치 드라이버는 `evaluation/run_eval3d_all.py`입니다.

---

## 1. 입력 전제 (Replica 7 scene 고정 경로)
스크립트들은 아래 GT 경로를 scene 이름으로 자동 조립합니다. 미리 있어야 합니다.

- 모델: `<ablation_root>/<scene><suffix>/point_cloud/iteration_*/point_cloud.ply`
- GT mesh: `data/replica/replica_v1/<scene>/habitat/mesh_semantic.ply`
- GT 라벨맵: `data/replica/replica_v1/<scene>/habitat/info_semantic.json`
- 카메라 궤적(정렬용): `data/replica/raw/from_dm_nerf/<scene>/traj_w_c.txt`
- COLMAP 포즈(정렬용): `data/replica_preprocess/<scene>/sparse/0/images.bin`
- (rs 필터용) `data/replica_preprocess/<scene>/rs_instance/*.png`

scene 목록은 7개 고정: office_0, office_2, office_3, office_4, room_0, room_1, room_2.
모델 폴더 이름은 `<scene><suffix>` 형태입니다 (예: suffix `_test` → `room_2_test`,
suffix `_abl` → `room_2_abl`). 폴더 구조에 맞게 `--suffix`를 지정하세요.

### rs_filter 가 핵심 옵션
- `--rs_filter` 를 켜면 GT를 **reduced-set(`rs_instance`)에 있는 객체로 한정**합니다.
  m2f 같은 2D 탐지기로 학습한 모델은 애초에 일부 객체만 잡으므로, GT도 그 부분집합으로
  맞춰야 공정합니다.
- **m2f로 학습한 모델(예: output/replica_best, output/replica_ablation)** → `--rs_filter` **켜기**.
- **GT instance mask로 학습한 모델(예: output/replica_GTinst)** → `--rs_filter` **끄기**(전체 GT).

---

## 2. STEP 1 — 정렬 (필수, 새 모델 폴더면 1회)
`align.json`을 만드는 단계입니다. 출력으로 나오는 NN_median 표는 정렬 품질 sanity check이고,
**핵심은 파일 생성**입니다. align.json이 없으면 뒤 두 스크립트가 동작하지 않습니다.

```bash
# 7개 scene 전부
python -m evaluation.eval3d_align --ablation_root output/replica_best --suffix _test

# 한 scene만
python -m evaluation.eval3d_align --ablation_root output/replica_best --suffix _test --scene room_2
```

NN_median이 5cm를 넘으면 `*** BAD ***`로 표시되지만, 저-opacity floater가 많은 scene
(예: room_0)은 정렬 자체는 정상이고 뒤 단계의 opacity gate가 걸러줍니다. cam_resid가
0.0000이면 카메라 정렬은 정확한 것입니다.

> 이미 align.json이 있으면 이 단계는 건너뛰고 STEP 2부터 하면 됩니다.

---

## 3. STEP 2-A — per-point 정확도 + Chamfer (`evaluation/eval3d_acc_chamfer.py`)
GT-객체 평균(mIoU)을 쓰지 않고, **점 단위 정확도**와 **instance별 Chamfer 거리**만 봅니다.
- 각 예측 instance를 그 점들의 최빈 GT 객체(dominant GT)에 매핑.
- `point_acc` = 전체 valid Gaussian 중 `dominant_gt(pred) == 실제 gt`인 비율.
- `mean_CD(m)` = 예측 instance 점들 ↔ 매핑된 GT 객체 mesh 점들 간 대칭 Chamfer 평균(미터).

```bash
# m2f 학습 모델 (rs 필터 ON)
python -m evaluation.eval3d_acc_chamfer --ablation_root output/replica_best --suffix _test --rs_filter

# GT-instance 학습 모델 (rs 필터 OFF = 전체 GT)
python -m evaluation.eval3d_acc_chamfer --ablation_root output/replica_GTinst/full --suffix _test

# 한 scene만 / opacity 가중 정확도
python -m evaluation.eval3d_acc_chamfer --ablation_root output/replica_best --suffix _test --rs_filter --scene room_2
python -m evaluation.eval3d_acc_chamfer --ablation_root output/replica_best --suffix _test --rs_filter --weight opacity
```

출력: 화면에 scene별 `point_acc / n_inst / mean_CD(m) / n_valid` 표 + MEAN.
저장: 각 `<model_dir>/eval3d/acc_chamfer.json` (instance별 Chamfer 전체 포함).

---

## 4. STEP 2-B — mIoU / Acc / PQ (`evaluation/eval_gaussian3d.py`, 배치는 `evaluation/run_eval3d_all.py`)
예측 클러스터와 GT 객체를 Hungarian으로 1:1 매칭(IoU≥τ)해 객체 단위 지표를 냅니다.
mIoU는 GT 객체별 IoU 평균이라 과분할/병합에 민감합니다.

### 7개 scene 배치 (실사용은 보통 이쪽)
```bash
# m2f 학습 모델 (rs 필터 ON)
python -m evaluation.run_eval3d_all --ablation_root output/replica_best --suffix _test --rs_filter

# GT-instance 학습 모델 (rs 필터 OFF)
python -m evaluation.run_eval3d_all --ablation_root output/replica_GTinst/full --suffix _test
```
출력: TABLE 1(coverage/nonvoid × τ=0.5/0.25, mIoU·Acc·PQ), gate on/off, opacity 민감도,
2D vs 3D 비교. 저장: 각 `<model_dir>/eval3d/metrics_all.json`.

### 단일 scene으로 직접 (경로를 명시해야 함)
```bash
python -m evaluation.eval_gaussian3d \
  --model_dir output/replica_best/room_2_test \
  --gt_mesh data/replica/replica_v1/room_2/habitat/mesh_semantic.ply \
  --info_json data/replica/replica_v1/room_2/habitat/info_semantic.json \
  --gt_set coverage --iou_thresh 0.5 --weight none \
  --rs_scene_root data/replica_preprocess/room_2     # rs 필터 (m2f 모델만)
```
주요 옵션: `--gt_set {coverage,nonvoid}`, `--iou_thresh 0.5|0.25`, `--weight {none,opacity}`,
`--rs_scene_root <preprocess/scene>` (생략 시 전체 GT). 저장: `metrics_<tag>.json`.

---

## 5. 전체 실행 예시 (처음부터)
```bash
DIR=output/replica_best ; SUF=_test
python -m evaluation.eval3d_align        --ablation_root $DIR --suffix $SUF              # 1) align.json 생성
python -m evaluation.eval3d_acc_chamfer  --ablation_root $DIR --suffix $SUF --rs_filter  # 2) point_acc + Chamfer
python -m evaluation.run_eval3d_all      --ablation_root $DIR --suffix $SUF --rs_filter  # 3) mIoU / Acc / PQ
```
GT-instance 학습 모델이면 `--rs_filter`만 빼면 됩니다.

---

## 6. 자주 막히는 점
- **`align.json 없음` 에러** → STEP 1(`evaluation/eval3d_align.py`)을 먼저 안 돌린 경우. 한 번 돌리면 됩니다.
- **`--suffix` 불일치** → 모델 폴더가 `<scene>_test`인데 `_abl`로 주면 폴더를 못 찾습니다. 실제
  폴더명을 보고 맞추세요.
- **rs_filter 켜고/끄고에 따라 숫자가 크게 달라짐** → 정상. 평가 대상 객체 수가 달라서입니다
  (rs: scene당 8~16개, 전체 GT: 47~85개). 같은 GT 설정끼리만 비교하세요.
- **공통 파라미터**: opacity_thr=0.5, max_dist=3×medianNN(opac>0.5), seed=42 (고정).
```
