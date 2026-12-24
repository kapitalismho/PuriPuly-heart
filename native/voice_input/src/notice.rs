use crate::{gesture::{Hand, Pose}, text::Image};
use std::time::{Duration, Instant};

pub const MAX_LINES: usize = 2;
pub const UNSEEN: Duration = Duration::from_secs(10);
pub const SEEN: Duration = Duration::from_secs(5);
const GLANCE: Duration = Duration::from_millis(300);
const FADE: Duration = Duration::from_millis(200);
const LOOKING_DEG: f32 = 25.0;
const WRIST: [f32; 3] = [0.05, 0.032, 0.166];
const GAP_M: f32 = 0.04;

pub struct Notice {
    pub image: Image,
    pub shown: Instant,
    looking: Option<Instant>,
    ends: Instant,
}

impl Notice {
    pub fn new(image: Image, now: Instant) -> Self {
        Self { image, shown: now, looking: None, ends: now + UNSEEN }
    }

    pub fn look(&mut self, now: Instant, looking: bool) {
        if self.ends != self.shown + UNSEEN { return; }
        if !looking {
            self.looking = None;
        } else if now - *self.looking.get_or_insert(now) >= GLANCE {
            self.ends = now + SEEN;
        }
    }

    pub fn alpha(&self, now: Instant) -> Option<f32> {
        let share = |span: Duration| (span.as_secs_f32() / FADE.as_secs_f32()).min(1.0);
        (now < self.ends).then(|| share(now - self.shown).min(share(self.ends - now)))
    }
}

type Vector = [f32; 3];

fn dot(a: Vector, b: Vector) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

fn sum(a: Vector, b: Vector, scale: f32) -> Vector { std::array::from_fn(|i| a[i] + b[i] * scale) }

fn unit(a: Vector) -> Option<Vector> {
    let length = dot(a, a).sqrt();
    (length > 0.001).then(|| a.map(|v| v / length))
}

fn cross(a: Vector, b: Vector) -> Vector {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn column(pose: &Pose, i: usize) -> Vector { std::array::from_fn(|row| pose[row][i]) }

pub struct Placement {
    pub transform: Pose,
    pub looking: bool,
}

pub fn place(hand: Hand, head: &Pose, controller: &Pose, height_m: f32) -> Option<Placement> {
    let mirror = match hand { Hand::Left => -1.0, Hand::Right => 1.0 };
    let local = [WRIST[0] * mirror, WRIST[1], WRIST[2]];
    let wrist: Vector = std::array::from_fn(|row| {
        dot([controller[row][0], controller[row][1], controller[row][2]], local) + controller[row][3]
    });
    let eyes = column(head, 3);
    let head_up = column(head, 1);
    let toward = unit(sum(eyes, wrist, -1.0))?;
    let up = unit(sum(head_up, toward, -dot(head_up, toward)))?;
    let center = sum(wrist, up, GAP_M + height_m / 2.0);
    let normal = unit(sum(eyes, center, -1.0))?;
    let right = unit(cross(head_up, normal))?;
    let axes = [right, cross(normal, right), normal, sum(center, column(controller, 3), -1.0)];
    let transform = std::array::from_fn(|row| axes.map(|axis| dot(column(controller, row), axis)));
    let looking = dot(column(head, 2), normal) >= LOOKING_DEG.to_radians().cos();
    Some(Placement { transform, looking })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f32, y: f32, z: f32) -> Pose { [[1., 0., 0., x], [0., 1., 0., y], [0., 0., 1., z]] }

    fn world(controller: &Pose, local: &Pose) -> Pose {
        std::array::from_fn(|row| std::array::from_fn(|i| {
            dot([controller[row][0], controller[row][1], controller[row][2]], column(local, i))
                + if i == 3 { controller[row][3] } else { 0.0 }
        }))
    }

    #[test]
    fn text_sits_above_either_wrist_upright_and_facing_the_eyes_however_the_hand_is_turned() {
        let head = at(0., 1.6, 0.);
        let turned = [[0., 0., 1., 0.1], [1., 0., 0., 1.3], [0., 1., 0., -0.4]];
        for controller in [at(0., 1.3, -0.4), turned] {
            for hand in [Hand::Left, Hand::Right] {
                let placed = place(hand, &head, &controller, 0.03).unwrap();
                let panel = world(&controller, &placed.transform);
                let center = column(&panel, 3);
                let normal = column(&panel, 2);
                let expected = unit(sum([0., 1.6, 0.], center, -1.0)).unwrap();
                assert!(dot(normal, expected) > 0.999);
                assert!(column(&panel, 0)[0] > 0.7 && column(&panel, 1)[1] > 0.0);
                assert!(dot(cross(column(&panel, 0), column(&panel, 1)), normal) > 0.999);
            }
        }
        assert!(place(Hand::Left, &head, &at(0., 1.55, -0.6), 0.03).unwrap().looking);
        assert!(!place(Hand::Left, &head, &at(0., 1.0, -0.4), 0.03).unwrap().looking);
        let left = place(Hand::Left, &head, &at(0., 1.3, -0.4), 0.03).unwrap().transform;
        let right = place(Hand::Right, &head, &at(0., 1.3, -0.4), 0.03).unwrap().transform;
        assert!(left[0][3] < 0.0 && (left[0][3] + right[0][3]).abs() < 0.001);
        assert!(place(Hand::Left, &head, &at(0.05, 1.568, -0.166), 0.03).is_none());
    }

    #[test]
    fn a_glance_starts_the_short_countdown_and_unseen_text_leaves_later() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let new = || Notice::new(Image(Vec::new()), start);

        let unseen = new();
        assert_eq!(unseen.alpha(at(5000)), Some(1.0));
        assert_eq!(unseen.alpha(at(10_000)), None);

        let mut seen = new();
        for ms in (1000..=1300).step_by(20) { seen.look(at(ms), true); }
        for ms in (1320..6000).step_by(20) { seen.look(at(ms), ms % 40 == 0); }
        assert_eq!(seen.alpha(at(6000)), Some(1.0));
        assert_eq!(seen.alpha(at(6300)), None);

        let mut brushed = new();
        for ms in (1000..9000).step_by(100) { brushed.look(at(ms), ms % 200 == 0); }
        assert_eq!(brushed.alpha(at(9000)), Some(1.0));

        let mut late = new();
        for ms in (9000..=9900).step_by(20) { late.look(at(ms), true); }
        assert_eq!(late.alpha(at(14_000)), Some(1.0));
    }
}
