//! Adam, written from Kingma & Ba 2014 (arXiv 1412.6980), Algorithm 1, in f32. Not from
//! Intel's HLSL: a reference copied from the code under test would agree with its bugs.
//!
//! Algorithm 1, per parameter, step t = 1, 2, ...:
//!   m_t = b1 * m_{t-1} + (1 - b1) * g_t
//!   v_t = b2 * v_{t-1} + (1 - b2) * g_t^2
//!   m^  = m_t / (1 - b1^t)
//!   v^  = v_t / (1 - b2^t)
//!   theta_t = theta_{t-1} - alpha * m^ / (sqrt(v^) + eps)
//! with m_0 = v_0 = 0.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub theta: f32,
    pub m: f32,
    pub v: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Hyper {
    pub alpha: f32,
    pub b1: f32,
    pub b2: f32,
    pub eps: f32,
}

/// The paper's defaults, which are also the constants Intel's host passes.
pub const PAPER: Hyper = Hyper {
    alpha: 1.0e-3,
    b1: 0.9,
    b2: 0.999,
    eps: 1.0e-8,
};

/// One Algorithm 1 step. `t` starts at 1.
pub fn step(s: State, g: f32, t: u32, h: Hyper) -> State {
    let m = h.b1 * s.m + (1.0 - h.b1) * g;
    let v = h.b2 * s.v + (1.0 - h.b2) * g * g;
    let m_hat = m / (1.0 - h.b1.powi(t as i32));
    let v_hat = v / (1.0 - h.b2.powi(t as i32));
    State {
        theta: s.theta - h.alpha * m_hat / (v_hat.sqrt() + h.eps),
        m,
        v,
    }
}

/// Distance between two finite f32 values in units in the last place.
pub fn ulp(a: f32, b: f32) -> u64 {
    fn ordered(x: f32) -> i64 {
        let bits = x.to_bits();
        if bits & 0x8000_0000 != 0 {
            -((bits & 0x7fff_ffff) as i64)
        } else {
            bits as i64
        }
    }
    (ordered(a) - ordered(b)).unsigned_abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Section 2.1 of the paper: on the first step the bias-corrected ratio is g / |g|, so the
    // effective step is alpha in magnitude whatever the gradient's scale.
    #[test]
    fn first_step_moves_theta_by_alpha() {
        for g in [1.0e-3f32, 0.5, -7.0, 123.0] {
            let next = step(
                State {
                    theta: 1.0,
                    m: 0.0,
                    v: 0.0,
                },
                g,
                1,
                PAPER,
            );
            let moved = 1.0 - next.theta;
            assert!(
                (moved.abs() - PAPER.alpha).abs() < 1.0e-6,
                "g {g} moved {moved}"
            );
            assert_eq!(moved.signum(), g.signum());
        }
    }

    // A zero gradient from a zero state must leave theta exactly where it was: the update is
    // 0 / (0 + eps) = 0, which is why eps sits outside the square root.
    #[test]
    fn zero_gradient_is_a_fixed_point() {
        let s = State {
            theta: 1.25,
            m: 0.0,
            v: 0.0,
        };
        for t in 1..50 {
            assert_eq!(step(s, 0.0, t, PAPER), s);
        }
    }

    #[test]
    fn ulp_counts_across_zero_and_within_a_binade() {
        assert_eq!(ulp(1.0, 1.0), 0);
        assert_eq!(ulp(1.0, f32::from_bits(1.0f32.to_bits() + 3)), 3);
        assert_eq!(ulp(f32::from_bits(1), -f32::from_bits(1)), 2);
    }
}
