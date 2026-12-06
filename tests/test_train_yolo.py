"""training/train_yolo.py 테스트 — mosaic 를 끄는 epoch 수 자동 계산."""


def test_close_mosaic_auto_keeps_mosaic_on_short_runs():
    from training.train_yolo import close_mosaic_epochs

    assert close_mosaic_epochs(50) == 10        # 긴 학습은 예전 기본값 그대로
    assert close_mosaic_epochs(9) == 1          # v2 처럼 짧은 학습도 대부분 mosaic 켜짐
    assert close_mosaic_epochs(4) == 1
    assert close_mosaic_epochs(1) == 0
    assert close_mosaic_epochs(9, 2) == 2
    assert close_mosaic_epochs(3, 10) == 2      # 전체보다 크면 1 epoch 는 mosaic 로
