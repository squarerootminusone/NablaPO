"""The joint environment (a TaskEnv): joystick and motion-tracking episodes for one policy, composed from the two
families' TaskEnvs.

- episode type: a per-env flag `mode` (1 joystick, 0 tracking) drawn at each reset with probability joystick_share;
  every function of an episode runs its own family's function (reset, step, reward, termination, truncation, hazard
  features), so a tracking episode is a tracking-family episode and a joystick episode a joystick-family one
- policy input: the families' common 10-frame proprioception history and the goal [tracking goal, joystick goal,
  mode], the other family's goal zero
- critic input: [tracking critic input, joystick critic input, mode], the other family's part zero
- reward terms: every term of both families, logged as tracking/<term> and joystick/<term> (zero in the other
  family's episodes); max_reward the larger of the two families'
- reset space: the tracking family's clip frames, followed by one index (in a bin of its own, never drawn by the
  reset sampler) that joystick episodes carry, so their returns stay out of the clip bins' statistics
- the physics step is one batched call of the backend on the setpoints of each episode's family
"""

import copy
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from mujoco import mjx

from ...core.tree import tree_where
from ..api import ObsLayout, Segment
from ..g1.env_base import G1EnvMixin
from ..joystick import env as jsenv
from ..tracking import env as trenv


class State(NamedTuple):
    dx: mjx.Data
    index: jnp.ndarray      # reset-space index: the clip frame (tracking episodes) or joy_index (joystick episodes)
    ep: jnp.ndarray
    hist: jnp.ndarray       # (HIST, PROPRIO_DIM)
    prev_a: jnp.ndarray
    xi: jsenv.Xi            # DR sample and command state (the joystick family's; tracking reads friction, bias, CoM)
    key: jnp.ndarray
    mode: jnp.ndarray       # () 1.0 joystick episode, 0.0 tracking episode


def joint_goal(g_tracking, g_joystick, mode):
    """[g_tracking (1 - mode), g_joystick mode, mode] along the last axis."""
    m = jnp.asarray(mode, jnp.float32)[..., None]
    return jnp.concatenate([g_tracking * (1.0 - m), g_joystick * m, m], -1)


class Mirror:
    """The joystick mirror on the joystick part of the goal; the tracking part is kept (the mirror loss uses steady
    joystick rows only, whose tracking part is zero)."""

    def __init__(self, js_mirror, g_tracking):
        self.m, self.gt = js_mirror, g_tracking
        self.hist, self.action, self.joints = js_mirror.hist, js_mirror.action, js_mirror.joints

    def goal(self, g):
        a, b = self.gt, self.gt + jsenv.GOAL_DIM
        return jnp.concatenate([g[..., :a], self.m.goal(g[..., a:b]), g[..., b:]], -1)


class FamilyView:
    """One family's TaskEnv (episodes of a single type, as the family's evaluators run them) with the joint goal:
    every function is the family's, policy_obs returns the goal at its place in the joint layout."""

    def __init__(self, env, mode, other_dim):
        self._env, self._mode, self._other = env, mode, other_dim

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._env, name)

    def bind(self, tables):
        return FamilyView(self._env.bind(tables), self._mode, self._other)

    def policy_obs(self, state, key):
        h, g = self._env.policy_obs(state, key)
        z = jnp.zeros(g.shape[:-1] + (self._other,), g.dtype)
        if self._mode == "joystick":
            return h, joint_goal(z, g, jnp.ones(g.shape[:-1]))
        return h, joint_goal(g, z, jnp.zeros(g.shape[:-1]))


class JointEnv(G1EnvMixin):
    wm_state = None

    def __init__(self, tr, js, share, bin_size):
        """tr: TrackingEnv; js: JoystickEnv (the same G1 model and control); share: probability of a joystick
        episode at a reset; bin_size: frames per reset-space bin."""
        assert tr.nu == js.nu and tr.dt == js.dt
        assert np.allclose(np.asarray(tr.action_scale), np.asarray(js.action_scale))
        assert tuple(tr.hazard_thresholds) == tuple(js.hazard_thresholds)
        assert tr.obs.decoder_tail == 0 and tr.obs.history == js.obs.history
        self.tr, self.js, self.share = tr, js, float(share)
        self.m, self.nu, self.action_dim, self.dt = js.m, js.nu, js.nu, js.dt
        self.action_scale = js.action_scale
        self.action_origin = js.action_origin  # joystick episodes; tracking episodes: the tracking family's base
        self.max_reward = max(float(tr.max_reward), float(js.max_reward))
        self.hazard_thresholds = js.hazard_thresholds
        self.physics = None
        self.n_frames = tr.n_frames
        nb = -(-tr.n_frames // bin_size)
        self.joy_index = nb * bin_size
        self.n_space = self.joy_index + 1
        self.valid = np.concatenate([np.asarray(tr.valid, bool), np.zeros(self.n_space - tr.n_frames, bool)])
        self.g_tracking, self.g_joystick = tr.obs.goal_dim, js.obs.goal_dim
        goal = tuple(tr.obs.goal) + tuple(js.obs.goal) + (
            Segment("mode", 1, 1.0, 0.0, "1 in joystick episodes (tracking goal zero), 0 in tracking episodes "
                                         "(joystick goal zero)"),)
        critic = (Segment("tracking", tr.obs.critic_dim), Segment("joystick", js.obs.critic_dim), Segment("mode", 1))
        self.obs = ObsLayout(js.obs.history, js.obs.history_len, goal, 0, critic)

    def tables(self):
        return {**self.tr.tables(), **self.js.tables()}

    def bind(self, tables):
        e = copy.copy(self)
        e.tr = self.tr.bind({k: tables[k] for k in self.tr.TABLES})
        e.js = self.js.bind({k: tables[k] for k in self.js.TABLES})
        return e

    # ---------------------------------------------------------------- the families' views of a joint state
    def _tr(self, s):
        xi = trenv.Xi(s.xi.friction, s.xi.enc_bias, s.xi.com)
        return trenv.State(s.dx, jnp.minimum(s.index, self.n_frames - 1), s.ep, s.hist, s.prev_a, xi, s.key)

    def _js(self, s):
        return jsenv.State(s.dx, s.index, s.ep, s.hist, s.prev_a, s.xi, s.key)

    def _merge(self, s, st, sj):
        """The joint state after one step from s: the joystick family's successor sj in joystick episodes, the
        tracking family's st otherwise (whose step leaves the DR sample and command state unchanged)."""
        j = s.mode > 0
        return State(tree_where(j, sj.dx, st.dx), jnp.where(j, s.index, st.index), st.ep,
                     jnp.where(j, sj.hist, st.hist), st.prev_a, tree_where(j, sj.xi, s.xi),
                     jnp.where(j, sj.key, st.key), s.mode)

    # ---------------------------------------------------------------- reset / observations
    def reset(self, key, index):
        """A joystick episode (standing start) with probability share, else a tracking episode at clip frame index."""
        km, kt, kj = jax.random.split(key, 3)
        j = jax.random.uniform(km) < self.share
        st = self.tr.reset(kt, jnp.minimum(index, self.n_frames - 1))
        sj = self.js.reset(kj, jnp.int32(0))
        xi = sj.xi._replace(friction=jnp.where(j, sj.xi.friction, st.xi.friction),
                            enc_bias=jnp.where(j, sj.xi.enc_bias, st.xi.enc_bias),
                            com=jnp.where(j, sj.xi.com, st.xi.com))
        return State(tree_where(j, sj.dx, st.dx), jnp.where(j, jnp.int32(self.joy_index), st.index), jnp.int32(0),
                     jnp.where(j, sj.hist, st.hist), jnp.zeros(self.nu), xi, jnp.where(j, sj.key, st.key),
                     j.astype(jnp.float32))

    def policy_obs(self, state, key):
        return state.hist.reshape(-1), joint_goal(self.tr.goal(self._tr(state), key), self.js.goal(self._js(state)),
                                                  state.mode)

    def critic_obs(self, state):
        m = state.mode
        return jnp.concatenate([self.tr.critic_obs(self._tr(state)) * (1.0 - m), self.js.critic_obs(self._js(state)) * m,
                                m[None]])

    # ---------------------------------------------------------------- step
    def ctrl(self, state, action):
        """Joint setpoints of the episode's family: the joystick family's (PD-gain scale, action delay) or the tracking
        family's (default pose or reference frame + scale x action)."""
        return jnp.where(state.mode > 0, self.js.ctrl_state(self._js(state), action),
                         self.tr.ctrl_of(action, jnp.minimum(state.index, self.n_frames - 1)))

    def batch_step(self, state, action):
        phys = self.physics[state.index.shape[0]]
        out = phys.step(state.dx.qpos, state.dx.qvel, state.dx.qacc_warmstart, jax.vmap(self.ctrl)(state, action),
                        state.xi.friction, state.xi.com)
        if len(out) == 8:
            _, v, w, qn, xp, xq, cv, sc = out
            return jax.vmap(self.finish_physics_kin)(state, action, qn, v, w, xp, xq, cv, sc)
        q, v, w = out
        return jax.vmap(self.finish_physics)(state, action, q, v, w)

    def step(self, state, action):
        raise NotImplementedError("the joint task steps whole batches (batch_step)")

    def finish_physics(self, state, action, qpos, qvel, warm):
        st = self.tr.finish_physics(self._tr(state), action, qpos, qvel, warm)
        sj = self.js.finish_physics(self._js(state), action, qpos, qvel, warm)
        return self._merge(state, st, sj)

    def finish_physics_kin(self, state, action, *kin):
        st = self.tr.finish_physics_kin(self._tr(state), action, *kin)
        sj = self.js.finish_physics_kin(self._js(state), action, *kin)
        return self._merge(state, st, sj)

    # ---------------------------------------------------------------- reward / termination
    def reward(self, prev, state, action):
        """(total, terms): the episode family's reward; terms of both families under tracking/ and joystick/, each
        zero in the other family's episodes."""
        m = state.mode
        rt, tt = self.tr.reward(self._tr(prev), self._tr(state), action)
        rj, tj = self.js.reward(self._js(prev), self._js(state), action)
        terms = {**{f"tracking/{k}": v * (1.0 - m) for k, v in tt.items()},
                 **{f"joystick/{k}": v * m for k, v in tj.items()}}
        return jnp.where(m > 0, rj, rt), terms

    def terminated(self, state):
        return jnp.where(state.mode > 0, self.js.terminated(self._js(state)), self.tr.terminated(self._tr(state)))

    def truncated(self, state):
        return (state.mode == 0) & self.tr.truncated(self._tr(state))

    def hazard_features(self, state):
        return jnp.where(state.mode > 0, self.js.hazard_features(self._js(state)),
                         self.tr.hazard_features(self._tr(state)))

    row_groups = 2

    def row_group(self, state):
        """The row group of the learner's per-group batch statistics (learner.window.group_stats): 0 tracking, 1
        joystick episodes."""
        return (state.mode > 0).astype(jnp.int32)

    def mirror(self):
        return Mirror(self.js.mirror(), self.g_tracking)

    def mirror_weight(self, state):
        """Rows of the mirror loss: the joystick family's (steady walking) in joystick episodes, none in tracking
        episodes."""
        return self.js.mirror_weight(self._js(state)) * state.mode

    # ---------------------------------------------------------------- replay rows
    @staticmethod
    def compact(state):
        dx = state.dx
        return dict(qpos=dx.qpos, qvel=dx.qvel, qacc_warmstart=dx.qacc_warmstart, index=state.index, ep=state.ep,
                    hist=state.hist, prev_a=state.prev_a, xi=state.xi, key=state.key, mode=state.mode)

    def restore(self, c):
        s = self.js.restore(c)
        return State(s.dx, c["index"], c["ep"], c["hist"], c["prev_a"], c["xi"], c["key"], c["mode"])
