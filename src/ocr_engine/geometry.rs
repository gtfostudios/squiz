//! Oriented bounding-box geometry: convex hull, minimum-area fitting, and quad expansion.

/// Oriented 4-point quadrilateral in `[tl, tr, br, bl]` order (original image coordinates).
#[derive(Debug, Clone)]
pub(crate) struct OrientedQuad {
    pub pts: [(f32, f32); 4],
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct OrientedRect {
    pub cx: f32,
    pub cy: f32,
    pub ux: f32,
    pub uy: f32,
    pub half_w: f32,
    pub half_h: f32,
}

/// Andrew's monotone chain convex hull + edge-aligned minimum-area bounding rectangle.
pub(crate) fn fit_oriented_bounds(points: &[(f32, f32)]) -> OrientedRect {
    let hull = convex_hull(points);
    if hull.len() < 3 {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &(x, y) in points {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        return OrientedRect {
            cx: (min_x + max_x) * 0.5,
            cy: (min_y + max_y) * 0.5,
            ux: 1.0,
            uy: 0.0,
            half_w: ((max_x - min_x) * 0.5).max(1.0),
            half_h: ((max_y - min_y) * 0.5).max(1.0),
        };
    }

    let mut best_area = f32::INFINITY;
    let mut best = OrientedRect {
        cx: 0.0,
        cy: 0.0,
        ux: 1.0,
        uy: 0.0,
        half_w: 1.0,
        half_h: 1.0,
    };

    for i in 0..hull.len() {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % hull.len()];
        let dx = p1.0 - p0.0;
        let dy = p1.1 - p0.1;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-4 {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        let vx = -uy;
        let vy = ux;

        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &(x, y) in &hull {
            let u = x * ux + y * uy;
            let v = x * vx + y * vy;
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }

        let w = (max_u - min_u).max(1.0);
        let h = (max_v - min_v).max(1.0);
        let area = w * h;
        if area < best_area {
            best_area = area;
            let cu = (min_u + max_u) * 0.5;
            let cv = (min_v + max_v) * 0.5;
            best = OrientedRect {
                cx: cu * ux + cv * vx,
                cy: cu * uy + cv * vy,
                ux,
                uy,
                half_w: w * 0.5,
                half_h: h * 0.5,
            };
        }
    }

    best
}

pub(crate) fn convex_hull(points: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    pts.dedup();
    if pts.len() <= 2 {
        return pts;
    }

    let cross = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| -> f32 {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };

    let mut lower = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Expand an oriented rectangle outward by `d = area * expansion_ratio / perimeter`.
pub(crate) fn expand_oriented_quad(r: OrientedRect, expansion_ratio: f32) -> [(f32, f32); 4] {
    let w = r.half_w * 2.0;
    let h = r.half_h * 2.0;
    let area = w * h;
    let perim = 2.0 * (w + h);
    let d = if perim > 1e-4 {
        (area * expansion_ratio) / perim
    } else {
        1.0
    };
    let hw = r.half_w + d;
    let hh = r.half_h + d;
    let vx = -r.uy;
    let vy = r.ux;

    [
        (r.cx - hw * r.ux - hh * vx, r.cy - hw * r.uy - hh * vy),
        (r.cx + hw * r.ux - hh * vx, r.cy + hw * r.uy - hh * vy),
        (r.cx + hw * r.ux + hh * vx, r.cy + hw * r.uy + hh * vy),
        (r.cx - hw * r.ux + hh * vx, r.cy - hw * r.uy + hh * vy),
    ]
}

/// Order 4 quad corners clockwise as `[top-left, top-right, bottom-right, bottom-left]`.
pub(crate) fn order_quad_points(mut pts: [(f32, f32); 4]) -> [(f32, f32); 4] {
    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let (tl, bl) = if pts[0].1 <= pts[1].1 {
        (pts[0], pts[1])
    } else {
        (pts[1], pts[0])
    };
    let (tr, br) = if pts[2].1 <= pts[3].1 {
        (pts[2], pts[3])
    } else {
        (pts[3], pts[2])
    };
    [tl, tr, br, bl]
}

#[inline]
pub(crate) fn dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_oriented_bounds_tracks_tilted_strip_tightly() {
        let angle = 10.0_f32.to_radians();
        let (ca, sa) = (angle.cos(), angle.sin());
        let mut pts = Vec::new();
        for x in [0.0f32, 100.0] {
            for y in [0.0f32, 10.0] {
                pts.push((x * ca - y * sa, x * sa + y * ca));
            }
        }
        let r = fit_oriented_bounds(&pts);
        let area = (r.half_w * 2.0) * (r.half_h * 2.0);
        assert!(
            area < 1050.0,
            "expected tight oriented area ~1000, got {area}"
        );
    }
}
