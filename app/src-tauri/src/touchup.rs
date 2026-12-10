//! The touch-up brush: strokes the user paints to keep or remove parts the model got wrong.
//!
//! Strokes are stored in full-image pixels and painted into a mask at whatever size is being rendered
//! (the preview or the full-size export), so they line up at both.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Stroke {
    /// Keep (paint the logo back in) or remove (erase).
    pub keep: bool,
    /// Brush radius in full-image pixels.
    pub radius: f32,
    /// The brush path in full-image pixels; one point is a dab.
    pub points: Vec<[f32; 2]>,
}

/// The strokes painted into a `w` × `h` mask, with stroke coordinates multiplied by `scale`. Each value
/// is +1 where the last stroke there was "keep", −1 for "remove", 0 where nothing was painted, and in
/// between on the anti-aliased brush edge. `None` without strokes.
pub fn mask(strokes: &[Stroke], w: usize, h: usize, scale: f32) -> Option<Vec<f32>> {
    if strokes.is_empty() || w == 0 || h == 0 {
        return None;
    }
    let mut m = vec![0.0f32; w * h];
    for s in strokes {
        let Some(&first) = s.points.first() else { continue };
        let r = (s.radius * scale).max(0.5);
        let pts: Vec<[f32; 2]> = s.points.iter().map(|p| [p[0] * scale, p[1] * scale]).collect();
        // The stroke's own bounding box, so a stroke costs only the pixels it can touch.
        let (mut x0, mut y0, mut x1, mut y1) = (first[0] * scale, first[1] * scale, first[0] * scale, first[1] * scale);
        for p in &pts {
            (x0, y0, x1, y1) = (x0.min(p[0]), y0.min(p[1]), x1.max(p[0]), y1.max(p[1]));
        }
        let bx0 = ((x0 - r - 1.0).floor().max(0.0) as usize).min(w);
        let by0 = ((y0 - r - 1.0).floor().max(0.0) as usize).min(h);
        let bx1 = ((x1 + r + 1.0).ceil().max(0.0) as usize).min(w);
        let by1 = ((y1 + r + 1.0).ceil().max(0.0) as usize).min(h);
        if bx0 >= bx1 || by0 >= by1 {
            continue;
        }
        let bw = bx1 - bx0;
        // Coverage of this stroke: the most any of its segments covers each pixel.
        let mut cov = vec![0.0f32; bw * (by1 - by0)];
        let segments: Vec<([f32; 2], [f32; 2])> =
            if pts.len() == 1 { vec![(pts[0], pts[0])] } else { pts.windows(2).map(|p| (p[0], p[1])).collect() };
        for (a, b) in segments {
            let sx0 = ((a[0].min(b[0]) - r - 1.0).floor().max(bx0 as f32) as usize).min(bx1);
            let sy0 = ((a[1].min(b[1]) - r - 1.0).floor().max(by0 as f32) as usize).min(by1);
            let sx1 = ((a[0].max(b[0]) + r + 1.0).ceil().max(0.0) as usize).min(bx1);
            let sy1 = ((a[1].max(b[1]) + r + 1.0).ceil().max(0.0) as usize).min(by1);
            for y in sy0..sy1 {
                for x in sx0..sx1 {
                    let d = distance_to_segment([x as f32 + 0.5, y as f32 + 0.5], a, b);
                    // A 1 px soft edge, so the brush outline is anti-aliased.
                    let c = (r + 0.5 - d).clamp(0.0, 1.0);
                    let i = (y - by0) * bw + (x - bx0);
                    cov[i] = cov[i].max(c);
                }
            }
        }
        let target = if s.keep { 1.0 } else { -1.0 };
        for y in by0..by1 {
            for x in bx0..bx1 {
                let c = cov[(y - by0) * bw + (x - bx0)];
                if c > 0.0 {
                    let v = &mut m[y * w + x];
                    *v += (target - *v) * c;
                }
            }
        }
    }
    Some(m)
}

fn distance_to_segment(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
    let (qx, qy) = (a[0] + t * dx - p[0], a[1] + t * dy - p[1]);
    (qx * qx + qy * qy).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stroke(keep: bool, radius: f32, points: &[[f32; 2]]) -> Stroke {
        Stroke { keep, radius, points: points.to_vec() }
    }

    #[test]
    fn no_strokes_no_mask() {
        assert!(mask(&[], 10, 10, 1.0).is_none());
    }

    #[test]
    fn a_line_covers_its_path_and_nothing_else() {
        let m = mask(&[stroke(true, 2.0, &[[2.0, 5.3], [17.0, 5.3]])], 20, 10, 1.0).unwrap();
        assert_eq!(m[5 * 20 + 10], 1.0); // on the line
        assert_eq!(m[5 * 20 + 2], 1.0); // at the start
        assert_eq!(m[0], 0.0); // far away
        assert_eq!(m[9 * 20 + 10], 0.0); // 4.2 px off the line, radius 2
        let edge = m[7 * 20 + 10]; // pixel centre 7.5 is 2.2 px from the line, radius 2: soft edge
        assert!(edge > 0.0 && edge < 1.0, "{edge}");
    }

    #[test]
    fn later_strokes_win() {
        let keep = stroke(true, 3.0, &[[5.0, 5.0]]);
        let remove = stroke(false, 3.0, &[[5.0, 5.0]]);
        let m = mask(&[keep.clone(), remove.clone()], 10, 10, 1.0).unwrap();
        assert_eq!(m[5 * 10 + 5], -1.0);
        let m = mask(&[remove, keep], 10, 10, 1.0).unwrap();
        assert_eq!(m[5 * 10 + 5], 1.0);
    }

    #[test]
    fn strokes_scale_with_the_preview() {
        // A dab at (40, 40) radius 8 in the full image lands at (10, 10) radius 2 in a quarter-size preview.
        let m = mask(&[stroke(false, 8.0, &[[40.0, 40.0]])], 20, 20, 0.25).unwrap();
        assert_eq!(m[10 * 20 + 10], -1.0);
        assert_eq!(m[10 * 20 + 14], 0.0);
    }

    #[test]
    fn strokes_off_the_image_are_ignored() {
        let m = mask(&[stroke(true, 2.0, &[[-50.0, -50.0], [-40.0, -40.0]])], 10, 10, 1.0).unwrap();
        assert!(m.iter().all(|&v| v == 0.0));
    }
}
