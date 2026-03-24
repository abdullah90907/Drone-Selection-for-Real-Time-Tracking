# Project Summary for Professor Jingjing Yao

## Title

Reliability Aware Drone Selection for Real Time Tracking

## Motivation

I designed this mini project to explore a systems level question that is closely related to Internet of Drones research: when a set of drones observes a moving target under changing communication conditions, which drones should actively participate at each time step?

In realistic settings, drone participation should not depend only on availability. It should also consider link reliability, target visibility, and remaining energy. This becomes especially important for real time tracking tasks where communication failures and low energy can hurt overall performance.

## Setup

I built a small Python simulation in which a fleet of drones observes a moving target over time. At each step, the controller chooses a subset of drones for participation.

Each drone has three changing attributes:

1. visibility score for the current target state,
2. link reliability under dynamic network conditions,
3. remaining energy.

## Compared strategies

1. Random selection
2. Round robin selection
3. Contribution aware selection

The contribution aware strategy ranks drones using a weighted score built from visibility, link reliability, and energy level.

## Main evaluation metrics

1. tracking error,
2. communication success rate,
3. average remaining energy,
4. selection fairness.

## Why this project matters

This small study is meant to show that even before full drone control or robotics deployment, it is possible to study key IoD system questions through careful software based experimentation.

It also reflects my broader interest in intelligent systems for dynamic environments, especially where learning, communication, and resource constraints interact.

## Intended next step

A natural next extension would be to combine this selection logic with adaptive communication scheduling or reinforcement learning for more responsive coordination.
