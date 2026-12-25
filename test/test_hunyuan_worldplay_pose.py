"""CPU checks for camera conditioning without loading the video model."""

import json

import torch

from openworldlib.synthesis.visual_generation.hunyuan_world.hunyuan_worldplay.commons.pose_utils import (
    pose_to_input,
)


def test_integer_camera_intrinsics_match_floating_point(tmp_path):
    extrinsic = torch.eye(4).tolist()
    camera = [[960, 0, 960], [0, 810, 540], [0, 0, 1]]
    pose = {"0": {"extrinsic": extrinsic, "K": camera}}
    path = tmp_path / "pose.json"
    path.write_text(json.dumps(pose), encoding="utf-8")

    _, intrinsics, _ = pose_to_input(str(path), latent_num=1)
    expected = torch.tensor(
        [[[0.5, 0, 0.5], [0, 0.75, 0.5], [0, 0, 1]]], dtype=torch.float64
    )
    torch.testing.assert_close(intrinsics, expected)

    pose["0"]["K"] = torch.tensor(camera, dtype=torch.float64).tolist()
    _, from_float, _ = pose_to_input(pose, latent_num=1)
    torch.testing.assert_close(intrinsics, from_float)
