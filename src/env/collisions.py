import math

import numpy as np


def check_sat_collision(corners1, corners2):
    def get_axes(corners):
        axes = []
        for i in range(len(corners)):
            edge = corners[(i + 1) % len(corners)] - corners[i]
            normal = np.array([-edge[1], edge[0]])
            norm = np.linalg.norm(normal)
            if norm > 0:
                axes.append(normal / norm)
        return axes

    def project(corners, axis):
        dots = [np.dot(c, axis) for c in corners]
        return min(dots), max(dots)

    axes = get_axes(corners1) + get_axes(corners2)
    min_overlap = float("inf")
    best_axis = None

    for axis in axes:
        minA, maxA = project(corners1, axis)
        minB, maxB = project(corners2, axis)
        overlap = min(maxA, maxB) - max(minA, minB)

        if overlap <= 0:
            return None

        if overlap < min_overlap:
            min_overlap, best_axis = overlap, axis

    return min_overlap, best_axis


def get_contact_point(r1, r2):
    """Find the approximate contact point between two colliding robots."""
    contact_points = []
    
    def get_local_p(p, r):
        dx = p[0] - r.x
        dy = p[1] - r.y
        rad = math.radians(-r.angle)
        lx = dx * math.cos(rad) - dy * math.sin(rad)
        ly = dx * math.sin(rad) + dy * math.cos(rad)
        return lx, ly
        
    for p in r1.get_corners():
        lx, ly = get_local_p(p, r2)
        if abs(lx) <= r2.width / 2 and abs(ly) <= r2.width / 2:
            contact_points.append(p)
            
    for p in r2.get_corners():
        lx, ly = get_local_p(p, r1)
        if abs(lx) <= r1.width / 2 and abs(ly) <= r1.width / 2:
            contact_points.append(p)
            
    if len(contact_points) > 0:
        return np.mean(contact_points, axis=0)
    else:
        # Fallback to center point between them if no vertex is strictly inside
        return np.array([(r1.x + r2.x)/2, (r1.y + r2.y)/2])


def get_robot_global_velocity(robot):
    rad = math.radians(robot.angle)
    forward_vec = np.array([math.cos(rad), math.sin(rad)])
    side_vec = np.array([-math.sin(rad), math.cos(rad)])
    return robot.v * forward_vec + robot.v_side * side_vec


def ray_intersect_segment(ray_origin, ray_dir, p1, p2):
    """
    Find intersection distance between a ray (origin, direction) and a line segment (p1, p2).
    Returns distance 't' from ray_origin if intersected, else None.
    ray_dir must be normalized.
    """
    v1 = ray_origin - p1
    v2 = p2 - p1
    v3 = np.array([-ray_dir[1], ray_dir[0]]) # perpendicular to ray_dir
    
    dot = np.dot(v2, v3)
    if abs(dot) < 1e-6:
        return None # parallel
        
    t1 = (v2[0] * v1[1] - v2[1] * v1[0]) / dot # distance along the ray
    t2 = np.dot(v1, v3) / dot   # position along the segment (0 to 1)
    
    if t1 >= 0.0 and 0.0 <= t2 <= 1.0:
        return t1
    return None

def raycast_robot(ray_origin, ray_dir, target_robot):
    """
    Casts a ray against a robot's hit box (represented by its 4 corners).
    Returns the shortest distance to intersection, or None if missed.
    """
    corners = target_robot.get_corners()
    min_dist = float('inf')
    hit = False
    
    for i in range(len(corners)):
        p1 = corners[i]
        p2 = corners[(i + 1) % len(corners)]
        dist = ray_intersect_segment(ray_origin, ray_dir, p1, p2)
        if dist is not None and dist < min_dist:
            min_dist = dist
            hit = True
            
    return min_dist if hit else None

