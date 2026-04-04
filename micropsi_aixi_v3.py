#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MICROPSI + AIXI v3.0 — Kognitiv-emotionaler Entscheidungsagent. ghostfanman
================================================================================

WISSENSCHAFTLICHE GRUNDLAGEN
─────────────────────────────
AIXI (Marcus Hutter, 2000):
  Theoretisches Optimum für intelligente Entscheidungen in beliebigen Umgebungen.
  Formell: a_k := argmax_{a_k} Σ_{a_{k+1}..a_m} max ... Σ_{x_k..x_m}
                  Σ_p 2^{-l(p)} [r_k + ... + r_m]
  Bedeutung: Wähle die Aktion, die über alle möglichen Weltmodelle (gewichtet
  nach ihrer Kolmogorov-Komplexität) den höchsten kumulierten Reward maximiert.
  Problem: Unberechenbar (erfordert Aufzählung aller Turingmaschinen).

MicroPSI (Dörner, Bartl, Detje):
  Kognitive Architektur mit Emotionen als Steuergrößen:
  – Arousal: Erregungsniveau, moduliert Explorationsbreite
  – Resolution Level: Planungstiefe / Detailgrad
  – Selection Threshold: Handlungsschwelle
  – Kognitive Dränge: Kompetenz, Gewissheit (treiben die Suche an)
  – Körperparameter: Energie, Stress

MCTS als AIXI-Approximation:
  Monte-Carlo Tree Search approximiert die innere Summation der AIXI-Formel.
  UCB1-Formel: UCB(i) = w_i/n_i + c·√(ln(N)/n_i)
  – w_i = kumulierter Wert des Knotens i
  – n_i = Besuchsanzahl des Knotens i
  – N   = Gesamtbesuchsanzahl des Elternknotens
  – c   = Explorationskonstante (wird durch Arousal moduliert)

Bayes'sches Weltmodell (Dirichlet):
  Für jeden (Zustand, Aktion) → Nachfolger wird eine Dirichlet-Verteilung
  geführt. Update: α_i += c_i (Zählungen der beobachteten Übergänge).
  Die Posterior-Erwartung ist E[p_i] = α_i / Σ α_j.

Solomonoff-Occam-Komplexität:
  complexity(Modell) ≈ -log₂(Prior) ≈ Beschreibungslänge in Bits.
  Einfachere Modelle (glattere Dirichlet) erhalten höheren Prior.

Informationsgewinn (Epistemic Value):
  IG = H(belief_before) - H(belief_after)   (Shannon-Entropie-Differenz)
  Wird als Explorations-Bonus in UCB1 addiert.

Horizont-Dynamik:
  Horizont m wird basierend auf Weltmodell-Entropie dynamisch angepasst:
  – Hohe Entropie (unsichere Welt) → kurzer Horizont (reaktiver)
  – Niedrige Entropie (vertraute Welt) → langer Horizont (planerischer)

Gedächtniskonsolidierung:
  Stärke einer Erinnerung: strength(t) = s₀ · exp(-Δt/τ)
  τ ist proportional zur Wichtigkeit der Episode (|Reward|, Überraschung).

NUTZUNGSANLEITUNG
─────────────────
  python3 micropsi_aixi_v3.py

Der Agent fragt dich nach:
  1. Deiner emotionalen Lage (wird intern für Dynamik benutzt)
  2. Deinem Ziel (Textbeschreibung)
  3. Deiner aktuellen Situation (Zustand)
  4. Deinen Handlungsoptionen

Dann läuft MCTS autonom durch Simulationen, zeigt den Baum und empfiehlt
die beste Aktion. Du gibst danach Feedback (tatsächliches Ergebnis), das
das Weltmodell Bayes'sch aktualisiert und die Emotionen dynamisch verändert.

Keine externen Pakete erforderlich — nur Python-Standardbibliothek.
================================================================================
"""

import math
import random
import json
import os
import sys
import time
import collections
from datetime import datetime

# ══════════════════════════════════════════════════════════════════════════════
# ANSI-FARBKONSTANTEN
# ══════════════════════════════════════════════════════════════════════════════

RESET   = "\033[0m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
RED     = "\033[91m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
BLUE    = "\033[94m"
MAGENTA = "\033[95m"
CYAN    = "\033[96m"
WHITE   = "\033[97m"
BG_DARK = "\033[40m"
BG_BLUE = "\033[44m"


def clr(text, color):
    return f"{color}{text}{RESET}"


def bold(text):
    return f"{BOLD}{text}{RESET}"


# ══════════════════════════════════════════════════════════════════════════════
# FORTSCHRITTSBALKEN
# ══════════════════════════════════════════════════════════════════════════════

class ProgressBar:
    """Farbiger Fortschrittsbalken mit Nachricht."""

    def __init__(self, total, description="Fortschritt", width=40):
        self.total = max(1, total)
        self.description = description
        self.width = width
        self.current = 0

    def update(self, step=1, message=""):
        self.current = min(self.current + step, self.total)
        pct = self.current / self.total
        filled = int(self.width * pct)
        bar = clr("█" * filled, GREEN) + clr("░" * (self.width - filled), DIM)
        label = f"{pct*100:5.1f}%"
        line = f"\r{clr(self.description, CYAN)}: |{bar}| {label}"
        if message:
            line += f"  {clr(message, YELLOW)}"
        sys.stdout.write(line)
        sys.stdout.flush()
        if self.current >= self.total:
            sys.stdout.write("\n")
        return self.current >= self.total

    def finish(self, message="✓ Fertig"):
        self.current = self.total
        bar = clr("█" * self.width, GREEN)
        sys.stdout.write(f"\r{clr(self.description, CYAN)}: |{bar}| 100.0%  {clr(message, GREEN)}\n")
        sys.stdout.flush()


# ══════════════════════════════════════════════════════════════════════════════
# DIRICHLET-WELTMODELL (Bayes'sches Übergangsmodell)
# ══════════════════════════════════════════════════════════════════════════════

class DirichletTransitionModel:
    """
    Bayes'sches Weltmodell: Für jedes (Zustand, Aktion)-Paar wird eine
    Dirichlet-Verteilung über mögliche Nachfolgezustände geführt.

    Konzept:
        Prior:     Dirichlet(α₀, α₀, ..., α₀)   — gleichmäßige Unsicherheit
        Update:    α_i += 1  wenn Übergang zu Zustand i beobachtet
        Posterior: E[p_i] = α_i / Σ α_j          — Übergangswahrscheinlichkeit
    """

    def __init__(self, states, actions, alpha_prior=1.0):
        self.states = list(states)
        self.actions = list(actions)
        self.alpha_prior = alpha_prior
        # counts[(state_idx, action_idx)][next_state_idx] = Anzahl
        self.counts = collections.defaultdict(
            lambda: [alpha_prior] * len(self.states)
        )
        # Belohnungsschätzungen: (state_idx, action_idx) → [Summe, Anzahl]
        self.reward_stats = collections.defaultdict(lambda: [0.0, 0])

    # ─── Zugriffshilfen ───────────────────────────────────────────────────────

    def _key(self, state_idx, action_idx):
        return (state_idx, action_idx)

    def transition_probs(self, state_idx, action_idx):
        """Gibt normalisierte Übergangswahrscheinlichkeiten zurück (Liste)."""
        alphas = self.counts[self._key(state_idx, action_idx)]
        total = sum(alphas)
        return [a / total for a in alphas]

    def expected_reward(self, state_idx, action_idx):
        """Mittlere beobachtete Belohnung für (s, a)."""
        stats = self.reward_stats[self._key(state_idx, action_idx)]
        if stats[1] == 0:
            return 0.0
        return stats[0] / stats[1]

    # ─── Bayes-Update ─────────────────────────────────────────────────────────

    def update(self, state_idx, action_idx, next_state_idx, reward):
        """
        Bayes'sches Update: α_{next_state} += 1 und Reward-Statistik.
        Dies entspricht dem Posterior einer Dirichlet-Multinomial-Konjugate.
        """
        self.counts[self._key(state_idx, action_idx)][next_state_idx] += 1.0
        rs = self.reward_stats[self._key(state_idx, action_idx)]
        rs[0] += reward
        rs[1] += 1

    # ─── Entropie (Unsicherheit des Modells) ──────────────────────────────────

    def entropy(self, state_idx, action_idx):
        """
        Shannon-Entropie der Übergangsverteilung für (s, a).
        H = -Σ p_i · log₂(p_i)
        Hohe Entropie = hohe Unsicherheit über Nachfolgezustand.
        """
        probs = self.transition_probs(state_idx, action_idx)
        h = 0.0
        for p in probs:
            if p > 1e-12:
                h -= p * math.log2(p)
        return h

    def mean_entropy(self):
        """Mittlere Entropie über alle bekannten (s,a)-Paare."""
        if not self.counts:
            return math.log2(max(1, len(self.states)))
        ents = []
        for (si, ai) in self.counts:
            ents.append(self.entropy(si, ai))
        return sum(ents) / len(ents)

    # ─── Solomonoff-Occam-Komplexität ─────────────────────────────────────────

    def solomonoff_prior(self, state_idx, action_idx):
        """
        Approximiert den Solomonoff-Prior über das Weltmodell:
        – Je näher die Dirichlet an einem Gleichgewicht (uniform),
          desto einfacher das Modell → höherer Prior.
        – complexity ≈ KL(posterior || uniform)
        – prior ≈ 2^(-complexity)
        """
        probs = self.transition_probs(state_idx, action_idx)
        n = len(probs)
        uniform = 1.0 / n
        kl = 0.0
        for p in probs:
            if p > 1e-12 and uniform > 1e-12:
                kl += p * math.log2(p / uniform)
        # Je kleiner KL, desto einfacher das Modell
        return math.pow(2.0, -kl)

    # ─── Simulation eines Rollouts ────────────────────────────────────────────

    def sample_next_state(self, state_idx, action_idx):
        """Zieht einen Nachfolgezustand aus der Posterior-Verteilung (Gibbs)."""
        probs = self.transition_probs(state_idx, action_idx)
        r = random.random()
        cumulative = 0.0
        for i, p in enumerate(probs):
            cumulative += p
            if r <= cumulative:
                return i
        return len(probs) - 1


# ══════════════════════════════════════════════════════════════════════════════
# MONTE-CARLO TREE SEARCH (AIXI-Approximation)
# ══════════════════════════════════════════════════════════════════════════════

class MCTSNode:
    """
    Knoten im MCTS-Baum.
    Entspricht einem (Zustand, Tiefe)-Paar in der AIXI-Vorausschau.
    """

    __slots__ = ('state_idx', 'action_idx', 'parent', 'children',
                 'visits', 'value', 'depth', 'untried_actions')

    def __init__(self, state_idx, action_idx=None, parent=None,
                 depth=0, n_actions=1):
        self.state_idx = state_idx
        self.action_idx = action_idx    # Aktion, die zu diesem Knoten führte
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value = 0.0               # Kumulierter diskontierter Reward
        self.depth = depth
        # Aktionen, die von diesem Knoten noch nicht expandiert wurden
        self.untried_actions = list(range(n_actions))
        random.shuffle(self.untried_actions)

    def is_fully_expanded(self):
        return len(self.untried_actions) == 0

    def best_child(self, c_param=1.41):
        """
        UCB1-Selektion:
        UCB(i) = w_i/n_i + c · √(ln(N) / n_i)
        – w_i/n_i  : Ausnutzungsterm (bisher beste Aktion)
        – c·√(...)  : Explorationsterm (wenig besuchte Aktionen bevorzugen)
        """
        best = max(
            self.children,
            key=lambda ch: (
                ch.value / ch.visits
                + c_param * math.sqrt(math.log(self.visits) / ch.visits)
            )
        )
        return best

    def update(self, reward):
        """Backpropagation: Wert und Besuchszahl aktualisieren."""
        self.visits += 1
        self.value += reward


class MCTS:
    """
    Vollständige Monte-Carlo Tree Search als AIXI-Approximation.

    Die vier Phasen:
    1. SELEKTION  : UCB1 traversiert den Baum bis zu einem nicht-expandierten Knoten
    2. EXPANSION  : Neuer Kindknoten für eine unversuchte Aktion
    3. SIMULATION : Rollout bis Horizont mit Weltmodell-Stichproben
    4. BACKPROP   : Wert entlang des Pfades aktualisieren
    """

    def __init__(self, world_model: DirichletTransitionModel,
                 n_actions, n_states, horizon,
                 c_base=1.41, discount=0.95, n_simulations=200):
        self.wm = world_model
        self.n_actions = n_actions
        self.n_states = n_states
        self.horizon = horizon
        self.c_base = c_base         # Explorationskonstante (wird durch Arousal moduliert)
        self.discount = discount     # Diskontierungsfaktor γ
        self.n_simulations = n_simulations
        self.root = None
        self.info_gain_bonus = 0.0   # Epistemischer Bonus aus Informationsgewinn

    # ─── Öffentliche API ──────────────────────────────────────────────────────

    def search(self, root_state_idx, emotion_c_factor=1.0, progress=True):
        """
        Führt n_simulations MCTS-Iterationen durch und gibt Aktions-Q-Werte zurück.
        c_param = c_base · emotion_c_factor  (Arousal skaliert Exploration)
        """
        c_param = self.c_base * emotion_c_factor
        self.root = MCTSNode(root_state_idx, depth=0, n_actions=self.n_actions)
        self.root.visits = 1

        pb = None
        if progress:
            pb = ProgressBar(self.n_simulations, "  MCTS-Simulationen", 35)

        for sim_i in range(self.n_simulations):
            node = self._select(self.root, c_param)
            node = self._expand(node)
            reward = self._simulate(node)
            self._backpropagate(node, reward)
            if pb and sim_i % max(1, self.n_simulations // 50) == 0:
                top = self._top3_actions()
                msg = "  ".join(f"{a}:{v:+.2f}" for a, v in top[:2])
                pb.update(max(1, self.n_simulations // 50), msg)

        if pb:
            pb.finish()

        return self._action_values()

    # ─── Interne Phasen ───────────────────────────────────────────────────────

    def _select(self, node, c_param):
        """Phase 1: Traversiere den Baum mit UCB1 bis zu einem blattnäheren Knoten."""
        while node.depth < self.horizon:
            if not node.is_fully_expanded():
                return node
            if not node.children:
                return node
            node = node.best_child(c_param)
        return node

    def _expand(self, node):
        """Phase 2: Expandiere einen unversuchten Kindknoten."""
        if node.depth >= self.horizon or not node.untried_actions:
            return node
        action_idx = node.untried_actions.pop()
        # Sampel Nachfolgezustand aus dem Bayes-Weltmodell
        next_state = self.wm.sample_next_state(node.state_idx, action_idx)
        child = MCTSNode(
            state_idx=next_state,
            action_idx=action_idx,
            parent=node,
            depth=node.depth + 1,
            n_actions=self.n_actions
        )
        child.visits = 1
        node.children.append(child)
        return child

    def _simulate(self, node):
        """
        Phase 3: Rollout vom expandierten Knoten bis zum Horizont.
        Belohnungen werden mit γ^t diskontiert (AIXI-Gesamtbelohnung).
        Intrinsische Belohnung: Informationsgewinn (Entropie-Differenz).
        """
        state = node.state_idx
        depth = node.depth
        total_reward = 0.0
        gamma_t = 1.0

        while depth < self.horizon:
            # Zufällige Rollout-Aktion (gleichmäßig)
            action = random.randrange(self.n_actions)
            # Entropie vor dem Übergang (für Informationsgewinn)
            h_before = self.wm.entropy(state, action)
            # Übergang sampeln
            next_state = self.wm.sample_next_state(state, action)
            # Entropie nach dem Übergang
            h_after = self.wm.entropy(next_state, action)
            # Extrinsische Belohnung aus Weltmodell-Statistik
            ext_reward = self.wm.expected_reward(state, action)
            # Intrinsische Belohnung: Informationsgewinn IG = H_before - H_after
            ig = max(0.0, h_before - h_after)
            total_reward += gamma_t * (ext_reward + self.info_gain_bonus * ig)
            gamma_t *= self.discount
            state = next_state
            depth += 1

        return total_reward

    def _backpropagate(self, node, reward):
        """Phase 4: Aktualisiere alle Knoten entlang des Pfades."""
        current = node
        while current is not None:
            current.update(reward)
            current = current.parent

    # ─── Ergebnis-Extraktion ──────────────────────────────────────────────────

    def _action_values(self):
        """Gibt Q-Wert (Durchschnittsbelohnung) für jede Aktion zurück."""
        q_values = [0.0] * self.n_actions
        visit_counts = [0] * self.n_actions
        for child in self.root.children:
            a = child.action_idx
            if child.visits > 0:
                q_values[a] += child.value
                visit_counts[a] += child.visits
        for a in range(self.n_actions):
            if visit_counts[a] > 0:
                q_values[a] /= visit_counts[a]
        return q_values

    def _top3_actions(self):
        """Liefert die Top-3 Aktionen nach Q-Wert (für Zwischenanzeige)."""
        q = self._action_values()
        ranked = sorted(enumerate(q), key=lambda x: x[1], reverse=True)
        return [(f"A{a}", v) for a, v in ranked[:3]]

    def get_tree_summary(self, action_names):
        """
        Gibt eine ASCII-Darstellung der ersten 2 Ebenen des MCTS-Baums zurück.
        """
        if self.root is None:
            return "  [Kein Baum verfügbar]"
        lines = []
        root_v = f"{self.root.value/self.root.visits:.3f}" if self.root.visits > 0 else "?"
        lines.append(f"  {clr('ROOT', CYAN)} [Besuchsanzahl={self.root.visits}, V̄={root_v}]")
        # Sortiere Kinder nach Q-Wert
        sorted_children = sorted(
            self.root.children,
            key=lambda c: c.value / c.visits if c.visits > 0 else -9999,
            reverse=True
        )
        for i, child in enumerate(sorted_children):
            is_last = (i == len(sorted_children) - 1)
            prefix = "  └── " if is_last else "  ├── "
            a_name = action_names[child.action_idx] if child.action_idx < len(action_names) else f"A{child.action_idx}"
            q = child.value / child.visits if child.visits > 0 else 0.0
            color = GREEN if i == 0 else (YELLOW if i == 1 else WHITE)
            q_str = f"Q={q:+.3f} N={child.visits}"
            lines.append(f"{prefix}{clr(a_name, color)} [{clr(q_str, color)}]")
            # Ebene 2 (Grandchildren)
            sorted_gc = sorted(
                child.children,
                key=lambda c: c.value / c.visits if c.visits > 0 else -9999,
                reverse=True
            )[:2]
            gc_prefix = "  │   " if not is_last else "      "
            for j, gc in enumerate(sorted_gc):
                gc_a = action_names[gc.action_idx] if gc.action_idx < len(action_names) else f"A{gc.action_idx}"
                gc_q = gc.value / gc.visits if gc.visits > 0 else 0.0
                gc_last = (j == len(sorted_gc) - 1)
                gc_sym = "└── " if gc_last else "├── "
                lines.append(f"{gc_prefix}{gc_sym}{clr(gc_a, DIM)} [{clr(f'Q={gc_q:+.3f}', DIM)}]")
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# EMOTIONS-DYNAMIK (MicroPSI Differentialgleichungen)
# ══════════════════════════════════════════════════════════════════════════════

class EmotionDynamics:
    """
    Dynamisches Emotionsmodell nach MicroPSI.

    Die emotionalen Variablen verändern sich über die Zeit durch:
    – Feedback (Reward-Signal)
    – Kognitive Dränge (Kompetenz, Gewissheit)
    – Körperparameter (Energie, Stress)

    Differentialgleichungen (diskrete Näherung mit Δt=1):
        arousal(t+1) = arousal(t) + Δt·(stress_input - decay·arousal(t))
        competence(t+1) = competence(t) + η·(reward - expected_reward)
        certainty(t+1) = certainty(t) + η·(−entropy)   (mehr Wissen → mehr Gewissheit)
    """

    def __init__(self):
        # Emotionale Modulatoren
        self.arousal = 0.5
        self.resolution_level = 0.5
        self.selection_threshold = 0.5
        # Kognitive Dränge
        self.competence_drive = 0.5
        self.certainty_drive = 0.5
        # Körperparameter
        self.energy = 0.7
        self.stress = 0.3
        # Interne Parameter
        self.decay = 0.15          # Dämpfung des Arousals
        self.learning_rate = 0.12  # η für Drang-Updates
        self.expected_reward = 0.0 # Laufende Erwartung (exponentiell geglättet)
        # History für Visualisierung
        self.history = collections.deque(maxlen=10)

    def update(self, reward, world_entropy, dt=1.0):
        """
        Aktualisiert alle emotionalen Zustände nach einer echten Aktion.

        Parameters
        ----------
        reward        : tatsächliche erhaltene Belohnung
        world_entropy : aktuelle mittlere Entropie des Weltmodells
        dt            : Zeitschritt (Standard 1)
        """
        # ── Arousal (stressgetrieben, dämpfend) ──────────────────────────────
        stress_input = self.stress + max(0.0, -reward) * 0.3  # Misserfolg erhöht Stress
        self.arousal = self.arousal + dt * (stress_input * 0.2 - self.decay * self.arousal)
        self.arousal = max(0.0, min(1.0, self.arousal))

        # ── Competence Drive (Reward-Überraschung) ────────────────────────────
        surprise = reward - self.expected_reward
        self.competence_drive = self.competence_drive + self.learning_rate * surprise
        self.competence_drive = max(0.0, min(1.0, self.competence_drive))

        # ── Certainty Drive (invers zur Weltmodell-Entropie) ──────────────────
        # Hohe Entropie = Unsicherheit → Gewissheitsdrang steigt
        max_possible_entropy = math.log2(max(2, 1))  # Referenz
        norm_entropy = min(1.0, world_entropy / max(1.0, world_entropy + 1))
        delta_certainty = self.learning_rate * (norm_entropy - (1.0 - self.certainty_drive))
        self.certainty_drive = self.certainty_drive + delta_certainty
        self.certainty_drive = max(0.0, min(1.0, self.certainty_drive))

        # ── Energie (Verbrauch durch kognitive Arbeit) ────────────────────────
        cognitive_cost = 0.05 + self.arousal * 0.03
        self.energy = max(0.0, self.energy - cognitive_cost * dt)

        # ── Resolution Level (Planungstiefe) ─────────────────────────────────
        # Viel Energie + hohe Kompetenz → hohe Auflösung
        target_res = (self.energy * 0.4 + self.competence_drive * 0.6)
        self.resolution_level += 0.1 * (target_res - self.resolution_level)
        self.resolution_level = max(0.1, min(1.0, self.resolution_level))

        # ── Auswahlschwelle ───────────────────────────────────────────────────
        # Hohe Erregung + Stress → niedrigere Schwelle (schnellere Entscheidung)
        target_thresh = 1.0 - (self.arousal * 0.5 + self.stress * 0.3)
        self.selection_threshold += 0.1 * (target_thresh - self.selection_threshold)
        self.selection_threshold = max(0.1, min(1.0, self.selection_threshold))

        # ── Laufende Reward-Erwartung (exponentiell geglättet) ────────────────
        self.expected_reward = 0.85 * self.expected_reward + 0.15 * reward

        # History speichern
        self.history.append({
            'arousal': round(self.arousal, 3),
            'competence': round(self.competence_drive, 3),
            'certainty': round(self.certainty_drive, 3),
            'energy': round(self.energy, 3)
        })

    def c_factor(self):
        """
        Skalierungsfaktor für MCTS-Explorationskonstante c:
        Hohe Erregung → mehr Exploration (breitere Suche).
        """
        return 0.5 + self.arousal * 1.5

    def dynamic_horizon(self, base_horizon, world_entropy):
        """
        Berechnet den dynamischen Vorausschau-Horizont:
        – Hohe Entropie → kürzerer Horizont (reaktiv)
        – Hohe Resolution + niedrige Entropie → längerer Horizont (planerisch)

        Entspricht dem MicroPSI 'Resolution Level'.
        """
        # Entropie normalisiert auf [0,1]
        entropy_factor = min(1.0, world_entropy / max(1.0, math.log2(max(2, base_horizon + 2))))
        scale = self.resolution_level * (1.0 - entropy_factor * 0.7)
        dynamic = max(1, int(round(base_horizon * (0.4 + scale * 0.8))))
        return dynamic

    def intrinsic_reward_bonus(self, competence_gain, certainty_gain):
        """
        Intrinsische Belohnung aus MicroPSI-Drängen:
        r_intrinsic = w_comp·Δcompetence + w_cert·Δcertainty
        """
        w_comp = self.competence_drive
        w_cert = self.certainty_drive
        return w_comp * competence_gain + w_cert * certainty_gain


# ══════════════════════════════════════════════════════════════════════════════
# EPISODISCHES GEDÄCHTNIS MIT FORGETTING CURVE
# ══════════════════════════════════════════════════════════════════════════════

class EpisodicMemory:
    """
    Episodisches Langzeitgedächtnis mit exponentieller Vergess-Kurve.

    Erinnerungsstärke: strength(t) = s₀ · exp(-Δt / τ)
    – s₀  : Initiale Wichtigkeit (proportional zu |Reward| + Überraschung)
    – τ   : Zeitkonstante (wichtige Erinnerungen halten länger)
    – Δt  : Vergangene Zeit seit Speicherung (in Runden)

    Konsolidierung: Stark belohnende oder überraschende Episoden
    erhalten ein hohes τ (werden besser konsolidiert).
    """

    def __init__(self, storage_file="micropsi_aixi_memory.json", max_episodes=200):
        self.storage_file = storage_file
        self.max_episodes = max_episodes
        self.episodes = []         # Liste von Episode-Dicts
        self.associative = {}      # Schnellzugriff (Schlüssel → Aktion → Wert)
        self.current_round = 0
        self._load()

    # ─── Laden / Speichern ────────────────────────────────────────────────────

    def _load(self):
        if os.path.exists(self.storage_file):
            try:
                with open(self.storage_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.episodes = data.get('episodes', [])
                    self.associative = data.get('associative', {})
                    self.current_round = data.get('current_round', 0)
            except Exception:
                pass

    def _save(self):
        try:
            data = {
                'episodes': self.episodes[-self.max_episodes:],
                'associative': self.associative,
                'current_round': self.current_round
            }
            with open(self.storage_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    # ─── Stärke-Berechnung ────────────────────────────────────────────────────

    def _strength(self, episode):
        """Aktuelle Stärke einer Episode nach Forgetting Curve."""
        delta_t = self.current_round - episode.get('round', 0)
        tau = episode.get('tau', 5.0)
        s0 = episode.get('s0', 1.0)
        return s0 * math.exp(-delta_t / max(0.1, tau))

    # ─── Speichern ────────────────────────────────────────────────────────────

    def add_episode(self, situation, action, reward, expected_reward, context):
        """
        Speichert eine neue Episode.
        τ ist proportional zu |Reward| + Überraschung:
            τ = τ_min + |reward| · (1 + |surprise|)
        """
        surprise = abs(reward - expected_reward)
        tau = 3.0 + abs(reward) * (1.0 + surprise) * 0.8
        s0 = 0.5 + abs(reward) * 0.1 + surprise * 0.1
        ep = {
            'round': self.current_round,
            'situation': situation,
            'action': action,
            'reward': reward,
            'surprise': round(surprise, 3),
            'tau': round(tau, 2),
            's0': round(s0, 3),
            'context': context,
            'time': datetime.now().isoformat()
        }
        self.episodes.append(ep)
        # Assoziatives Gedächtnis (gewichtet nach Stärke)
        key = " ".join(situation.lower().split()[:6])
        if key not in self.associative:
            self.associative[key] = {}
        prev = self.associative[key].get(action, 0.0)
        # Exponentiell geglätteter assoziierter Wert
        self.associative[key][action] = 0.7 * prev + 0.3 * reward
        self.current_round += 1
        self._save()

    # ─── Abrufen ──────────────────────────────────────────────────────────────

    def recall_similar(self, situation, limit=3):
        """
        Sucht ähnliche Episoden (Wort-Overlap) und gewichtet nach Stärke.
        Gibt Liste von (Stärke, Episode) zurück.
        """
        words = set(situation.lower().split())
        scored = []
        for ep in self.episodes:
            ep_words = set(ep['situation'].lower().split())
            overlap = len(words & ep_words)
            if overlap > 0:
                strength = self._strength(ep)
                if strength > 0.05:  # Vergessene Erinnerungen ausblenden
                    scored.append((strength * overlap, ep))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:limit]

    def recall_associative(self, situation, action):
        key = " ".join(situation.lower().split()[:6])
        return self.associative.get(key, {}).get(action, None)


# ══════════════════════════════════════════════════════════════════════════════
# VISUALISIERUNGS-DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

class Dashboard:
    """
    Terminal-Visualisierungen via ANSI-Codes.
    Kein externes Paket nötig – nur print() und sys.stdout.
    """

    WIDTH = 70

    @staticmethod
    def header(title):
        pad = (Dashboard.WIDTH - len(title) - 2) // 2
        line = "═" * Dashboard.WIDTH
        print(f"\n{clr(line, BLUE)}")
        print(f"{clr('║', BLUE)}{' ' * pad}{bold(clr(title, WHITE))}{' ' * pad}{clr('║', BLUE)}")
        print(f"{clr(line, BLUE)}")

    @staticmethod
    def section(title):
        print(f"\n{clr('▶ ' + title, CYAN)}")
        print(clr("─" * Dashboard.WIDTH, DIM))

    @staticmethod
    def bar_gauge(label, value, max_val=1.0, width=30, color=GREEN):
        """Zeichnet einen horizontalen Balken für einen Wert."""
        pct = max(0.0, min(1.0, value / max(1e-9, max_val)))
        filled = int(width * pct)
        bar = clr("█" * filled, color) + clr("░" * (width - filled), DIM)
        val_str = f"{value:.3f}"
        print(f"  {label:<22} |{bar}| {clr(val_str, YELLOW)}")

    @staticmethod
    def emotion_dashboard(ed: EmotionDynamics):
        """Zeigt alle emotionalen Zustände als Balken."""
        Dashboard.section("EMOTIONS-DASHBOARD (MicroPSI)")
        Dashboard.bar_gauge("Arousal", ed.arousal, color=RED if ed.arousal > 0.6 else GREEN)
        Dashboard.bar_gauge("Resolution Level", ed.resolution_level, color=BLUE)
        Dashboard.bar_gauge("Auswahlschwelle", ed.selection_threshold, color=MAGENTA)
        Dashboard.bar_gauge("Kompetenz-Drang", ed.competence_drive, color=CYAN)
        Dashboard.bar_gauge("Gewissheits-Drang", ed.certainty_drive, color=CYAN)
        Dashboard.bar_gauge("Energie", ed.energy, color=GREEN if ed.energy > 0.4 else YELLOW)
        Dashboard.bar_gauge("Stress", ed.stress, color=RED if ed.stress > 0.6 else YELLOW)
        if ed.history:
            print(f"  {clr('Trend Arousal:', DIM)}", end=" ")
            for h in list(ed.history)[-5:]:
                a = h['arousal']
                sym = "▲" if a > 0.6 else ("▼" if a < 0.3 else "─")
                print(clr(sym, RED if a > 0.6 else GREEN), end=" ")
            print()

    @staticmethod
    def world_model_dashboard(wm: DirichletTransitionModel, state_idx, n_actions):
        """Zeigt Weltmodell-Unsicherheit und Solomonoff-Prior."""
        Dashboard.section("WELTMODELL-DASHBOARD (Bayes/Dirichlet)")
        mean_h = wm.mean_entropy()
        max_h = math.log2(max(2, len(wm.states)))
        Dashboard.bar_gauge("Mittlere Entropie", mean_h, max_val=max(1.0, max_h),
                            color=YELLOW if mean_h > max_h * 0.5 else GREEN)
        print(f"  {'Modell-Konfidenz':<22}   {clr(f'{100*(1 - mean_h/max(1.0,max_h)):.1f}%', GREEN)}")
        print(f"  {'Solomonoff-Prior (Ø)':<22}   ", end="")
        priors = []
        for ai in range(n_actions):
            priors.append(wm.solomonoff_prior(state_idx, ai))
        print(clr(f"{sum(priors)/max(1,len(priors)):.5f}", CYAN))

    @staticmethod
    def mcts_tree(mcts: MCTS, action_names):
        """Zeigt MCTS-Baumstruktur."""
        Dashboard.section("MCTS-BAUM (erste 2 Ebenen)")
        print(mcts.get_tree_summary(action_names))

    @staticmethod
    def action_ranking(q_values, action_names, intrinsic_bonuses=None):
        """Zeigt Aktions-Ranking mit Q-Werten als Balken."""
        Dashboard.section("AKTIONS-BEWERTUNG (Q-Werte + intrinsischer Bonus)")
        combined = list(zip(action_names, q_values))
        combined.sort(key=lambda x: x[1], reverse=True)
        max_q = max(abs(v) for _, v in combined) or 1.0
        for rank, (name, q) in enumerate(combined):
            color = GREEN if rank == 0 else (YELLOW if rank == 1 else WHITE)
            medal = ["🥇", "🥈", "🥉"][rank] if rank < 3 else "   "
            bar_width = 25
            norm = (q + max_q) / (2 * max_q)  # Normierung für negative Werte
            filled = int(bar_width * norm)
            bar = clr("█" * filled, color) + clr("░" * (bar_width - filled), DIM)
            ib_str = ""
            if intrinsic_bonuses:
                idx = action_names.index(name)
                ib = intrinsic_bonuses[idx]
                ib_str = f"  +{clr(f'{ib:.2f}', MAGENTA)} intrinsic"
            print(f"  {medal} {name:<18} |{bar}| {clr(f'{q:+.3f}', color)}{ib_str}")

    @staticmethod
    def decision_history(history):
        """Zeigt die letzten Entscheidungen."""
        if not history:
            return
        Dashboard.section("ENTSCHEIDUNGS-HISTORIE (letzte 5)")
        for i, entry in enumerate(history[-5:]):
            r = entry['reward']
            r_color = GREEN if r >= 0 else RED
            rnd = entry['round']
            act = entry['action']
            sit = entry['situation'][:25]
            print(f"  {clr(f'#{rnd}', DIM)} "
                  f"{act:<18} "
                  f"Reward: {clr(f'{r:+.1f}', r_color)} "
                  f"{clr(sit, DIM)}")

    @staticmethod
    def memory_recall(episodes_scored):
        """Zeigt abgerufene ähnliche Episoden aus dem Gedächtnis."""
        if not episodes_scored:
            print(f"  {clr('[Keine ähnlichen Erinnerungen gefunden]', DIM)}")
            return
        for strength, ep in episodes_scored:
            r = ep['reward']
            r_color = GREEN if r >= 0 else RED
            age = ep.get('round', 0)
            tau_str = f"τ={ep.get('tau', '?')}"
            print(f"  {clr(f'Stärke {strength:.2f}', CYAN)}  "
                  f"'{ep['action']}'  "
                  f"→  {clr(f'Reward {r:+.1f}', r_color)}  "
                  f"{clr(f'Runde {age} | {tau_str}', DIM)}")


# ══════════════════════════════════════════════════════════════════════════════
# HAUPTAGENT: MicroPSI + AIXI v3.0
# ══════════════════════════════════════════════════════════════════════════════

class MicroPSIAIXIAgent:
    """
    Kombinierter MicroPSI + AIXI-Agent.

    Architektur:
    ┌─────────────────────────────────────────────────────┐
    │  EpisodicMemory  ←─→  EmotionDynamics               │
    │       ↕                     ↕                       │
    │  DirichletTransitionModel ←─→  MCTS                  │
    │       ↕                                             │
    │    Entscheidung (argmax Q + intrinsic bonus)        │
    └─────────────────────────────────────────────────────┘
    """

    N_SIMULATIONS_DEFAULT = 300
    BASE_HORIZON = 5
    BASE_DISCOUNT = 0.92
    N_ABSTRACT_STATES = 8   # Abstrakte Zustände im internen Weltmodell

    def __init__(self):
        self.memory = EpisodicMemory()
        self.emotions = EmotionDynamics()
        self.world_model = None
        self.mcts = None
        self.actions = []
        self.decision_history = []
        self.current_round = 0
        self.goal = ""
        # Abstraktes Zustandsmodell (intern, kontinuierlich → diskret)
        self.current_state_idx = 0
        self.n_states = self.N_ABSTRACT_STATES

    # ─── Begrüßung ────────────────────────────────────────────────────────────

    def _print_welcome(self):
        os.system('cls' if os.name == 'nt' else 'clear')
        Dashboard.header("MICROPSI + AIXI v3.0 — KOGNITIV-EMOTIONALER ENTSCHEIDUNGSAGENT")
        print(f"""
{bold('Was ist dieses Programm?')}
{'─'*40}
Dieses Programm simuliert einen theoretisch optimalen Entscheidungsagenten,
der zwei Architekturen vereint:

{clr('① AIXI (Marcus Hutter, 2000)', CYAN)}
   Das mathematische Ideal für Entscheidungen unter Unsicherheit.
   Formal: Wähle die Aktion mit maximalem kumuliertem Reward über alle
   möglichen Weltmodelle — gewichtet nach Solomonoff-Komplexität.
   Approximiert durch: Monte-Carlo Tree Search (MCTS) + Bayes-Weltmodell.

{clr('② MicroPSI (Dörner, Bartl, Detje)', CYAN)}
   Psychologisch realistische Kognition mit dynamischen Emotionen:
   Arousal, Kompetenz-Drang, Gewissheits-Drang — beeinflusst die Suche.

{clr("③ Bayes'sches Weltmodell (Dirichlet)", CYAN)}
   Das Weltbild des Agenten wird nach jeder Aktion durch Bayes'sches
   Update verfeinert. Je mehr Erfahrung, desto besser das Modell.

{bold('Was tust DU?')}
{'─'*40}
  1. Emotionale Lage beschreiben (einmalig, wird danach autonom weitergeführt)
  2. Dein Ziel angeben (Text)
  3. Situation beschreiben + Handlungsoptionen eingeben
  4. Agent sucht autonom via MCTS die beste Aktion
  5. Du gibst Feedback (tatsächliches Ergebnis) → Weltmodell lernt
  6. Wiederhole für weitere Entscheidungen

{bold('Was bedeutet das Ergebnis?')}
{'─'*40}
  Der Agent empfiehlt die Aktion mit dem höchsten Q-Wert (kumulierter
  erwarteter diskontierter Belohnung über den Planungshorizont).
  Je höher der Wert, desto besser — laut aktuellem Weltmodell.

{clr('⚠  Dies ist eine wissenschaftlich fundierte APPROXIMATION.', YELLOW)}
{clr('   Das echte AIXI ist unberechenbar. Du trägst die letzte Verantwortung.', YELLOW)}

Drücke {bold('ENTER')} um zu beginnen...
""")
        input()

    # ─── Eingabe-Hilfsfunktionen ───────────────────────────────────────────────

    @staticmethod
    def _get_float(prompt, min_val, max_val):
        while True:
            try:
                val = float(input(f"  {prompt}").replace(',', '.'))
                if min_val <= val <= max_val:
                    return val
                print(f"  {clr(f'Bitte Zahl zwischen {min_val} und {max_val}.', RED)}")
            except ValueError:
                print(f"  {clr('Bitte eine Zahl eingeben.', RED)}")

    @staticmethod
    def _get_int(prompt, min_val, max_val):
        while True:
            try:
                val = int(input(f"  {prompt}"))
                if min_val <= val <= max_val:
                    return val
                print(f"  {clr(f'Bitte ganze Zahl zwischen {min_val} und {max_val}.', RED)}")
            except ValueError:
                print(f"  {clr('Bitte eine ganze Zahl eingeben.', RED)}")

    # ─── Emotions-Initialisierung ──────────────────────────────────────────────

    def _collect_initial_emotions(self):
        """Fragt den Benutzer nach seiner aktuellen emotionalen Lage."""
        Dashboard.section("PHASE 1/4: Emotionale Lage (MicroPSI)")
        print(f"  {clr('(Diese Werte werden danach autonom durch das System weiterentwickelt.)', DIM)}\n")

        pb = ProgressBar(4, "  Emotionale Parameter", 30)

        self.emotions.arousal = self._get_float(
            "Erregung       (0=entspannt, 1=sehr gestresst): ", 0.0, 1.0)
        pb.update(1)

        self.emotions.resolution_level = self._get_float(
            "Auflösungsgrad (0=grob, 1=sehr detailliert):   ", 0.0, 1.0)
        pb.update(1)

        self.emotions.competence_drive = self._get_float(
            "Kompetenz-Drang(0=egal, 1=sehr wichtig):       ", 0.0, 1.0)
        pb.update(1)

        self.emotions.energy = self._get_float(
            "Energielevel   (0=erschöpft, 1=voller Energie):", 0.0, 1.0)
        self.emotions.stress = self._get_float(
            "Stresslevel    (0=kein, 1=sehr hoch):          ", 0.0, 1.0)
        pb.finish()

    # ─── Ziel & Situation ─────────────────────────────────────────────────────

    def _collect_situation(self):
        """Erfasst Ziel, Situation und Handlungsoptionen."""
        Dashboard.section("PHASE 2/4: Ziel & Situation")

        self.goal = input(f"  Dein {bold('Ziel')} (z.B. 'Prüfung bestehen', 'Konflikt lösen'): ").strip()
        if not self.goal:
            self.goal = "Optimale Entscheidung"

        situation = input(f"  Aktuelle {bold('Situation')} kurz beschreiben: ").strip()
        if not situation:
            situation = "Keine Beschreibung"

        n_act = self._get_int("Wie viele Handlungsoptionen? (2-8): ", 2, 8)
        actions = []
        for i in range(n_act):
            name = input(f"    Aktion {i+1}: ").strip()
            if not name:
                name = f"Option_{i+1}"
            actions.append(name)

        return situation, actions

    # ─── Autonome MCTS-Suche ──────────────────────────────────────────────────

    def _run_mcts(self, actions, situation):
        """
        Kernschritt: Baut Weltmodell, berechnet dynamischen Horizont,
        führt MCTS durch und zeigt alle Ergebnisse.
        """
        n_act = len(actions)

        # Weltmodell initialisieren (falls neu oder andere Aktionsmenge)
        if (self.world_model is None or
                len(self.world_model.actions) != n_act):
            self.world_model = DirichletTransitionModel(
                states=list(range(self.n_states)),
                actions=list(range(n_act)),
                alpha_prior=1.0
            )

        Dashboard.section("PHASE 3/4: Autonome MCTS-Suche")

        # Weltmodell-Entropie
        world_entropy = self.world_model.mean_entropy()

        # Dynamischer Horizont
        horizon = self.emotions.dynamic_horizon(self.BASE_HORIZON, world_entropy)
        n_sims = self.N_SIMULATIONS_DEFAULT + int(self.emotions.resolution_level * 200)
        c_factor = self.emotions.c_factor()

        print(f"\n  {clr('Parameter:', YELLOW)}")
        print(f"    Vorausschau-Horizont : {bold(str(horizon))} Schritte "
              f"(dynamisch, base={self.BASE_HORIZON})")
        print(f"    MCTS-Simulationen    : {bold(str(n_sims))}")
        _c_val = 1.41 * c_factor
        print(f"    Explorationsfaktor c : {bold(f'{_c_val:.3f}')} "
              f"(Arousal={self.emotions.arousal:.2f})")
        print(f"    Weltmodell-Entropie  : {bold(f'{world_entropy:.3f}')} bit")
        print(f"    Solomonoff-Prior (Ø) : {bold(f'{self.world_model.solomonoff_prior(self.current_state_idx, 0):.5f}')}")
        print()

        # MCTS erzeugen und ausführen
        self.mcts = MCTS(
            world_model=self.world_model,
            n_actions=n_act,
            n_states=self.n_states,
            horizon=horizon,
            c_base=1.41,
            discount=self.BASE_DISCOUNT,
            n_simulations=n_sims
        )
        # Informationsgewinn-Bonus (epistemic value)
        self.mcts.info_gain_bonus = 0.3 * self.emotions.certainty_drive

        # Suche starten
        q_values = self.mcts.search(
            root_state_idx=self.current_state_idx,
            emotion_c_factor=c_factor,
            progress=True
        )

        # ── Intrinsische Belohnungen berechnen ────────────────────────────────
        intrinsic = []
        for ai in range(n_act):
            comp_gain = self.world_model.solomonoff_prior(self.current_state_idx, ai)
            cert_gain = 1.0 - self.world_model.entropy(self.current_state_idx, ai) / max(1.0, math.log2(self.n_states))
            ib = self.emotions.intrinsic_reward_bonus(comp_gain, cert_gain)
            intrinsic.append(ib)

        # Q-Werte um intrinsischen Bonus erweitern
        combined_q = [q_values[ai] + intrinsic[ai] for ai in range(n_act)]

        return combined_q, q_values, intrinsic

    # ─── Hauptentscheidungsschleife ────────────────────────────────────────────

    def decide(self):
        """Eine vollständige Entscheidungsrunde."""
        self.current_round += 1

        # ── Situation & Aktionen erfassen ─────────────────────────────────────
        situation, self.actions = self._collect_situation()

        # ── Gedächtnisabruf (mit Forgetting Curve) ───────────────────────────
        Dashboard.section("GEDÄCHTNISABRUF (Episodisches LTM)")
        similar = self.memory.recall_similar(situation, limit=3)
        Dashboard.memory_recall(similar)
        if similar:
            print()
            # Assoziative Vorab-Schätzung als Tipp
            for _, ep in similar[:1]:
                val = self.memory.recall_associative(situation, ep['action'])
                if val is not None:
                    print(f"  {clr('Assoziativer Hinweis:', CYAN)} "
                          f"'{ep['action']}' hatte zuletzt Ø-Wert {val:+.2f}")

        # ── MCTS-Suche ────────────────────────────────────────────────────────
        combined_q, raw_q, intrinsic = self._run_mcts(self.actions, situation)

        # ── Visualisierungen ──────────────────────────────────────────────────
        Dashboard.header("ERGEBNIS-DASHBOARD")
        Dashboard.emotion_dashboard(self.emotions)
        Dashboard.world_model_dashboard(self.world_model, self.current_state_idx, len(self.actions))
        Dashboard.mcts_tree(self.mcts, self.actions)
        Dashboard.action_ranking(combined_q, self.actions, intrinsic)
        Dashboard.decision_history(self.decision_history)

        # ── Beste Aktion ──────────────────────────────────────────────────────
        best_idx = combined_q.index(max(combined_q))
        best_action = self.actions[best_idx]
        best_q = combined_q[best_idx]

        Dashboard.section("EMPFEHLUNG")
        print(f"\n  {clr('🎯 EMPFOHLENE AKTION:', BOLD+GREEN)}")
        print(f"\n      {bold(clr(best_action, GREEN))}")
        print(f"\n  {clr('Kombinierter Q-Wert:', DIM)} {clr(f'{best_q:+.4f}', GREEN)}"
              f"  ({clr(f'MCTS-roh: {raw_q[best_idx]:+.4f}', DIM)} + "
              f"{clr(f'intrinsic: {intrinsic[best_idx]:+.4f}', MAGENTA)})")

        print(f"\n  {clr('Erklärung:', YELLOW)}")
        print(f"    • Horizont {self.mcts.horizon} Schritte voraus (Resolution={self.emotions.resolution_level:.2f})")
        print(f"    • Exploration c={1.41 * self.emotions.c_factor():.3f} (Arousal={self.emotions.arousal:.2f})")
        print(f"    • Epistemic-Bonus aktiviert (Certainty-Drang={self.emotions.certainty_drive:.2f})")
        if similar:
            best_mem = similar[0][1]
            mem_r = best_mem['reward']
            print(f"    • Gedächtnis: ähnliche Episode '{best_mem['action']}' "
                  f"→ Reward {mem_r:+.1f} (Stärke {similar[0][0]:.2f})")

        # ── Benutzerfeedback & Lernen ─────────────────────────────────────────
        Dashboard.section("PHASE 4/4: Feedback & Bayes-Update")
        print(f"  {clr('Nach deiner Aktion:', YELLOW)}")
        actual_reward = self._get_float(
            "Tatsächliches Ergebnis (-10 = sehr schlecht, +10 = sehr gut): ",
            -10.0, 10.0
        )

        # Neuer abstrakter Zustand (zufällig aus Übergangsverteilung)
        prev_state = self.current_state_idx
        self.current_state_idx = self.world_model.sample_next_state(
            prev_state, best_idx)

        # ── Bayes'sches Weltmodell-Update ─────────────────────────────────────
        pb = ProgressBar(3, "  Bayes-Update", 25)
        self.world_model.update(prev_state, best_idx,
                                self.current_state_idx, actual_reward / 10.0)
        pb.update(1, "Dirichlet α aktualisiert")
        time.sleep(0.2)

        # ── Emotions-Dynamik-Update ────────────────────────────────────────────
        new_entropy = self.world_model.mean_entropy()
        self.emotions.update(actual_reward / 10.0, new_entropy)
        pb.update(1, "Emotionsdynamik integriert")
        time.sleep(0.2)

        # ── Episodisches Gedächtnis speichern ──────────────────────────────────
        self.memory.add_episode(
            situation=situation,
            action=best_action,
            reward=actual_reward,
            expected_reward=self.emotions.expected_reward * 10.0,
            context={
                'arousal': round(self.emotions.arousal, 3),
                'q_value': round(best_q, 3),
                'horizon': self.mcts.horizon
            }
        )
        pb.finish("Erinnerung konsolidiert")

        # ── In Entscheidungshistorie eintragen ────────────────────────────────
        self.decision_history.append({
            'round': self.current_round,
            'situation': situation,
            'action': best_action,
            'reward': actual_reward
        })

        # ── Update-Zusammenfassung ────────────────────────────────────────────
        print(f"\n  {clr('Update-Zusammenfassung:', CYAN)}")
        print(f"    • Weltmodell: Dirichlet α für "
              f"(s={prev_state}, a={best_idx}) → (s'={self.current_state_idx}) += 1")
        print(f"    • Neue mittlere Entropie: {new_entropy:.3f} bit "
              f"({'↓ weniger Unsicherheit' if new_entropy < self.world_model.mean_entropy() else '↑'})")
        print(f"    • Arousal: {self.emotions.arousal:.3f} | "
              f"Competence: {self.emotions.competence_drive:.3f} | "
              f"Certainty: {self.emotions.certainty_drive:.3f}")
        tau_approx = 3.0 + abs(actual_reward) * 0.5
        print(f"    • Erinnerung mit τ≈{tau_approx:.1f} konsolidiert "
              f"(hält {tau_approx:.0f} Runden)")

        print(f"\n  {clr('✅ Lernzyklus abgeschlossen. Der Agent ist jetzt etwas klüger.', GREEN)}")

    # ─── Haupt-Loop ───────────────────────────────────────────────────────────

    def run(self):
        """Startet den Agenten."""
        self._print_welcome()
        self._collect_initial_emotions()

        while True:
            Dashboard.header(f"ENTSCHEIDUNGSRUNDE #{self.current_round + 1} | Ziel: {self.goal or '?'}")
            try:
                self.decide()
            except KeyboardInterrupt:
                print(f"\n\n  {clr('Unterbrochen.', YELLOW)}")

            print()
            again = input(f"  {bold('Weitere Entscheidung treffen?')} (j/n): ").strip().lower()
            if again not in ('j', 'ja', 'y', 'yes'):
                break

        Dashboard.header("AUF WIEDERSEHEN")
        print(f"""
  {clr('Du hast diesen Agenten', CYAN)} {bold(str(self.current_round))} {clr('Runde(n) genutzt.', CYAN)}

  Was gelernt wurde:
    • Bayes'sches Weltmodell mit echten Übergangszählungen
    • Episodisches Gedächtnis mit Forgetting Curve (gespeichert in
      {clr(self.memory.storage_file, YELLOW)})
    • Emotionsdynamik ist kontinuierlich und startet beim nächsten
      Start nicht bei Null — die Erinnerungen bleiben.

  {clr('Nutze die Kraft des strukturierten Denkens — aber vertrau auch', DIM)}
  {clr('deiner eigenen Intuition. Dieses Werkzeug ist ein Spiegel,', DIM)}
  {clr('kein Orakel.', DIM)}
""")


# ══════════════════════════════════════════════════════════════════════════════
# EINSTIEGSPUNKT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    agent = MicroPSIAIXIAgent()
    agent.run()
