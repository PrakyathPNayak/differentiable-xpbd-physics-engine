use crate::particle::ParticleSystem;
use crate::types::{Real, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Collider {
    Plane { normal: Vec3, offset: Real },
    Sphere { center: Vec3, radius: Real },
}

pub fn resolve_collisions(particles: &mut ParticleSystem, colliders: &[Collider]) {
    for i in 0..particles.len() {
        if particles.inv_masses[i] == 0.0 {
            continue;
        }
        for collider in colliders {
            match collider {
                Collider::Plane { normal, offset } => {
                    let d = particles.positions[i].dot(normal) - offset;
                    if d < 0.0 {
                        particles.positions[i] -= normal * d;
                    }
                }
                Collider::Sphere { center, radius } => {
                    let diff = particles.positions[i] - center;
                    let dist = diff.norm();
                    if dist < *radius && dist > 1e-12 {
                        let n = diff / dist;
                        particles.positions[i] = center + n * *radius;
                    }
                }
            }
        }
    }
}
