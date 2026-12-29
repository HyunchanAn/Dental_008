# [ 261229 1921 랩탑 개발팀 ] Dental_008#5 3클래스 후보 모델 후처리 연동 보고서

## 1. 개요

- 대상 후보 모델: `Dental_008_3cls_pediatric_v1_best.pt` (`SHA-256: 6a9b7e9c2df12e41d23353e71ddab9103f24f9a43afe55a21202b578bab6fb04`, HF commit `d5a33c5494919d30158ba40df1b74b28689ce107`)
- 확정 3클래스 스키마: `0=permanent_erupted` (`11~48`), `1=deciduous` (`51~85`), `2=tooth_germ` (2중 열 수평 기하학 기반 계승 영구치 위치 매핑)
- 기존 1클래스 프로덕션 가중치(`Dental_008_segmentation`, SHA-256 `88db875a...`) 기본값 유지.
- 이슈 코멘트: `https://github.com/HyunchanAn/Dental_008/issues/5#issuecomment-8182117770`

## 2. 저장소별 반영 내역 및 커밋 SHA

| 저장소 | 커밋 SHA | 주요 변경 내용 |
| --- | --- | --- |
| `Dental_Core` | `a13a4b8` | `ToothAnnotation` 하위호환 선택 필드(`tooth_class`, `tooth_class_id`, `is_tooth_germ`) 및 FDI 매핑 상수 추가 |
| `Dental_008` | `958d6a6` | `assign_dual_row_fdi_labels`, `hitl_seed.py` 3클래스 및 `pediatric_3cls` YOLO 내보내기, `tests/test_pediatric_3cls_hitl.py` 추가 |
| `Dental_010` | `400d75e` | `verify_missing_teeth` 내 잔존 유치(`UNCERTAIN_RETAINED_DECIDUOUS`) 및 치배(`UNCERTAIN_TOOTH_GERM_PRESENT`) 오탐 `verified_missing` 차단 |
| `Dental_Panoramic_Reader` | `6da1372` | `weights_manifest.yaml`에 `Dental_008_3cls_pediatric_candidate`(`default_enabled: false`, revision 40자 고정) 등록, `api_server.py` 3클래스 응답 필드 추가 |
| `Dental_015` | `ccff370` | `DetectedTooth` 3클래스 타입 및 캔버스 시각 구분(유치 청록 점선 `D#`, 치배 주황 점선 `G#`) |

## 3. 회귀 검증 결과

- `Dental_Core`: `pytest tests -v` -> `16 passed` (`22.61s`)
- `Dental_008`: `pytest tests/test_pediatric_3cls_hitl.py -v` -> `1 passed` (`1.82s`)
- `Dental_010`: `pytest tests -v` -> `6 passed` (`0.22s`)
- `Dental_Panoramic_Reader`: `pytest tests/test_api_and_pipeline.py -v` -> `11 passed`
- `Dental_015`: `npm test` -> `13 passed`, `npm run build` 통과 (`5.36s`)

## 4. 특이사항 및 잔여 조건

- `Dental_Core` 커밋 시 로컬 git 자동 `geometric-repack`에서 `unable to open loose object 732b11d9...` 경고가 발생했으나 커밋/푸시(`efde2d4..a13a4b8`)는 정상 완료.
- 실물 소아 파노라마 추론/육안 검수 및 Active Learning 2차 라벨 확인 후 1클래스 정본 교체 여부 최종 판정 필요.
