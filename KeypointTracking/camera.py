import os
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
import toml


@dataclass
class Camera:
    K: np.ndarray = None
    d: np.ndarray = None
    r: np.ndarray = None
    R: np.ndarray = None
    t: np.ndarray = None
    im_size: np.ndarray = None


def triangulate_simple(points, camera_mats):
    A = []
    for p, M in zip(points, camera_mats):
        x, y = p
        A.append(x * M[2] - M[0])
        A.append(y * M[2] - M[1])

    A = np.asarray(A)
    _, _, vh = np.linalg.svd(A)
    X = vh[-1]
    return X[:3] / X[3]


def rep_error(projected, observed):
    return np.linalg.norm(np.asarray(projected).reshape(-1) - np.asarray(observed).reshape(-1))


class System:
    def __init__(self, calib_path):
        self.calib_path = calib_path
        self.sys_dict = {}
        self.disturb = False

    def read_cam_params_from_toml(self, base_path):
        if ".toml" in base_path:
            cam_file = toml.load(base_path)
        else:
            cam_file = toml.load(os.path.join(base_path, "calibration.toml"))

        for cam_key in cam_file.keys():
            if cam_key == "metadata":
                continue

            cam = Camera()
            name = cam_file[cam_key]["name"]
            cam.K = np.array(cam_file[cam_key]["matrix"])
            cam.d = np.array(cam_file[cam_key]["distortions"])
            cam.r = np.array(cam_file[cam_key]["rotation"])
            cam.R = cv2.Rodrigues(cam.r)[0]
            cam.t = np.expand_dims(np.array(cam_file[cam_key]["translation"]), axis=1)
            cam.im_size = np.array(cam_file[cam_key]["size"])

            self.sys_dict[name] = cam

        self.sys_dict = dict(sorted(self.sys_dict.items()))

    def lift_marker(
        self,
        vis_labels,
        undist=True,
        ransac=False,
        orig_labels=None,
        min_nb_triang=2,
        max_nb_triang=0,
        ransac_minimal=True,
    ):
        points = {}
        cam_Ms = {}

        for name, coords in vis_labels.items():
            cam = self.sys_dict[name]
            coords = np.asarray(coords, dtype=float)

            if undist and not ransac:
                coords = cv2.undistortPoints(
                    coords.reshape(1, 1, 2),
                    cameraMatrix=cam.K,
                    distCoeffs=cam.d,
                )[0, 0, :]

            points[name] = coords
            cam_Ms[name] = np.vstack(
                (np.hstack((cam.R, cam.t)), np.array([0, 0, 0, 1]))
            )

        if ransac:
            X, best_index, triang_dic = self.ransac_triangulation(
                points,
                cam_Ms,
                orig_labels,
                min_nb_triang=min_nb_triang,
                max_nb_triang=max_nb_triang,
            )
            if ransac_minimal:
                return X, 0, 0, 0, 0
            return (
                X,
                np.array(list(triang_dic[best_index][2].values())).mean(),
                triang_dic[best_index][0],
                best_index,
                triang_dic,
            )

        X = triangulate_simple(list(points.values()), list(cam_Ms.values()))

        er_list = []
        for cam_name in vis_labels.keys():
            cam = self.sys_dict[cam_name]
            rvec = cv2.Rodrigues(cam.R)[0]
            x_2d_rep = np.squeeze(cv2.projectPoints(X, rvec, cam.t, cam.K, cam.d)[0], axis=1)

            target = orig_labels[cam_name] if self.disturb else vis_labels[cam_name]
            er_list.append(rep_error(x_2d_rep, target))

        return X, np.array(er_list).mean(), False, False, False

    def ransac_triangulation(self, dist_points, Ms, orig_points=None, min_nb_triang=2, max_nb_triang=0):
        names = list(dist_points.keys())
        max_len = max_nb_triang if max_nb_triang else len(names)

        sets = []
        for n in range(min_nb_triang, max_len + 1):
            sets.extend(combinations(names, n))

        triang_dict = {}

        for index, subset in enumerate(sets):
            point_list = []
            M_list = []

            for cam_name in subset:
                cam = self.sys_dict[cam_name]
                undist_point = cv2.undistortPoints(
                    dist_points[cam_name].reshape(1, 1, 2),
                    cameraMatrix=cam.K,
                    distCoeffs=cam.d,
                )[0, 0, :]

                point_list.append(undist_point)
                M_list.append(Ms[cam_name])

            X = triangulate_simple(point_list, M_list)

            er_list = {}
            for cam_name in dist_points.keys():
                cam = self.sys_dict[cam_name]
                rvec = cv2.Rodrigues(cam.R)[0]
                x_2d_rep = np.squeeze(cv2.projectPoints(X, rvec, cam.t, cam.K, cam.d)[0], axis=1)

                target = orig_points[cam_name] if self.disturb else dist_points[cam_name]
                er_list[cam_name] = rep_error(x_2d_rep, target)

            triang_dict[index] = [subset, X, er_list]

        if not triang_dict:
            return -1 * np.ones(3), -1, triang_dict

        best_index = min(
            triang_dict,
            key=lambda k: np.array(list(triang_dict[k][2].values())).mean(),
        )

        return triang_dict[best_index][1], best_index, triang_dict