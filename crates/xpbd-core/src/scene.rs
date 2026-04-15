use crate::collision::Collider;
use crate::constraint::{Constraint, DistanceConstraint};
use crate::particle::ParticleSystem;
use crate::types::{Real, SimConfig, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParticleData {
    pub position: [Real; 3],
    pub velocity: [Real; 3],
    pub mass: Real,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ConstraintData {
    Distance {
        a: usize,
        b: usize,
        rest_length: Real,
        compliance: Real,
    },
    Bending {
        particles: [usize; 4],
        rest_angle: Real,
        compliance: Real,
    },
    Volume {
        particles: [usize; 4],
        rest_volume: Real,
        compliance: Real,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scene {
    pub config: SimConfig,
    pub particles: Vec<ParticleData>,
    pub constraints: Vec<ConstraintData>,
    pub colliders: Vec<Collider>,
}

impl Scene {
    /// Convert scene description to runtime particle system + constraints.
    pub fn build(&self) -> (ParticleSystem, Vec<Box<dyn Constraint>>) {
        let mut ps = ParticleSystem::new();
        for p in &self.particles {
            ps.add_particle(
                Vec3::new(p.position[0], p.position[1], p.position[2]),
                Vec3::new(p.velocity[0], p.velocity[1], p.velocity[2]),
                p.mass,
            );
        }

        let mut constraints: Vec<Box<dyn Constraint>> = Vec::new();
        for cd in &self.constraints {
            match cd {
                ConstraintData::Distance {
                    a,
                    b,
                    rest_length,
                    compliance,
                } => {
                    constraints.push(Box::new(DistanceConstraint::new(
                        *a,
                        *b,
                        *rest_length,
                        *compliance,
                    )));
                }
                ConstraintData::Bending {
                    particles,
                    rest_angle,
                    compliance,
                } => {
                    constraints.push(Box::new(crate::constraint::BendingConstraint::new(
                        *particles,
                        *rest_angle,
                        *compliance,
                    )));
                }
                ConstraintData::Volume {
                    particles,
                    rest_volume,
                    compliance,
                } => {
                    constraints.push(Box::new(crate::constraint::VolumeConstraint::new(
                        *particles,
                        *rest_volume,
                        *compliance,
                    )));
                }
            }
        }

        (ps, constraints)
    }

    /// Serialize scene to RON string.
    pub fn to_ron(&self) -> Result<String, ron::Error> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
    }

    /// Deserialize scene from RON string.
    pub fn from_ron(s: &str) -> Result<Self, ron::error::SpannedError> {
        ron::from_str(s)
    }
}
