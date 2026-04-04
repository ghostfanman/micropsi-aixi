# MicroPSI + AIXI — Kognitiv-emotionaler Entscheidungsagent

> Eine wissenschaftlich fundierte Approximation des theoretisch optimalen AIXI-Agenten,  
> kombiniert mit der psychologisch realistischen MicroPSI-Kognitionsarchitektur.

---

## Inhalt

- [Überblick](#überblick)
- [Wissenschaftliche Grundlagen](#wissenschaftliche-grundlagen)
- [Features](#features)
- [Architektur](#architektur)
- [Installation & Start](#installation--start)
- [Bedienung (Schritt für Schritt)](#bedienung-schritt-für-schritt)
- [Ausgabe & Interpretation](#ausgabe--interpretation)
- [Technische Referenz](#technische-referenz)
- [Einschränkungen](#einschränkungen)
- [Literatur](#literatur)
- [Lizenz](#lizenz)

---

## Überblick

Dieses Projekt implementiert einen **autonomen Entscheidungsagenten**, der zwei theoretische Systeme vereint:

- **AIXI** (Marcus Hutter, 2000): Das mathematisch beweisbar optimale Modell für intelligentes Handeln unter Unsicherheit — approximiert durch Monte-Carlo Tree Search (MCTS) und ein Bayes'sches Weltmodell.
- **MicroPSI** (Dörner, Bartl, Detje): Eine psychologisch realistische kognitive Architektur mit dynamischen Emotionen, kognitiven Drängen und episodischem Gedächtnis.

Das Skript läuft vollständig im Terminal, benötigt **keine externen Pakete** und speichert Erfahrungen persistent als JSON-Datei, sodass der Agent mit jeder Nutzung dazulernt.

---

## Wissenschaftliche Grundlagen

### AIXI (Hutter, 2000)

AIXI ist das theoretische Optimum für einen universellen intelligenten Agenten:

```
a_k := argmax_{a_k} Σ_{a_{k+1}..a_m} max ... Σ_{x_k..x_m}
        Σ_p  2^{-l(p)}  ·  [r_k + r_{k+1} + ... + r_m]
```

| Symbol | Bedeutung |
|--------|-----------|
| `a_k`  | Gewählte Aktion im Schritt k |
| `r_k`  | Belohnung im Schritt k |
| `2^{-l(p)}` | Solomonoff-Prior (einfachere Modelle wahrscheinlicher) |
| `m`    | Vorausschau-Horizont |

Da AIXI unberechenbar ist (erfordert Aufzählung aller Turingmaschinen), approximiert dieses Skript die Formel durch:
- **MCTS** für die Maximierung über Aktionsfolgen
- **Dirichlet-Weltmodell** für die Summation über Weltmodelle
- **Solomonoff-Occam-Prior** aus der KL-Divergenz der Übergangsverteilung

### MicroPSI (Dörner, Bartl, Detje)

MicroPSI modelliert kognitive Prozesse über emotional gesteuerte Variablen:

| Variable | Funktion |
|----------|----------|
| **Arousal** | Erregungsniveau → skaliert MCTS-Exploration |
| **Resolution Level** | Planungstiefe → bestimmt Vorausschau-Horizont |
| **Selection Threshold** | Handlungsschwelle → moduliert Entscheidungsschärfe |
| **Competence Drive** | Streben nach Kompetenzgefühl → intrinsische Belohnung |
| **Certainty Drive** | Streben nach Gewissheit → epistemischer Bonus |

Die emotionalen Zustände entwickeln sich autonom nach diskreten Differentialgleichungen:

```
arousal(t+1)    = arousal(t) + Δt · (stress_input · 0.2  −  decay · arousal(t))
competence(t+1) = competence(t) + η · (reward − expected_reward)
certainty(t+1)  = certainty(t) + η · (norm_entropy − (1 − certainty(t)))
```

### Bayes'sches Weltmodell (Dirichlet-Multinomial)

Für jedes `(Zustand, Aktion)`-Paar wird eine Dirichlet-Verteilung geführt:

```
Prior:     Dir(α₀, α₀, ..., α₀)
Update:    α_{s'} += 1  nach Übergang zu Zustand s'
Posterior: E[p_{s'}] = α_{s'} / Σ α_j
```

### Solomonoff-Occam-Komplexität

```
complexity = KL(posterior || uniform)
prior      = 2^{-complexity}
```

Einfachere, gleichmäßigere Weltmodelle erhalten höheren Prior.

### Informationsgewinn (Epistemic Value)

```
IG = H(belief_before) − H(belief_after)
```

Wird als Explorations-Bonus in UCB1 addiert: der Agent sucht nicht nur Belohnung, sondern auch Wissen.

### Gedächtniskonsolidierung (Forgetting Curve)

```
strength(t) = s₀ · exp(−Δt / τ)
```

- `s₀` — initiale Wichtigkeit (proportional zu `|Reward| + Überraschung`)
- `τ`  — Zeitkonstante (wichtige Episoden halten länger)
- `Δt` — vergangene Runden seit Speicherung

---

## Features

| Feature | Beschreibung |
|---------|-------------|
| **Vollständige MCTS** | Selection (UCB1), Expansion, Simulation (Rollout), Backpropagation |
| **Dynamischer Horizont** | Passt sich an Weltmodell-Entropie an (reaktiv bei Unsicherheit, planerisch bei Vertrautheit) |
| **Bayes-Weltmodell** | Dirichlet-Posterior wird nach jeder Aktion aktualisiert |
| **Solomonoff-Prior** | Berechnet aus KL-Divergenz, präferiert einfache Modelle |
| **Epistemic Value** | Informationsgewinn als UCB1-Bonus (fördert Exploration des Unbekannten) |
| **Intrinsische Belohnungen** | Kompetenz- und Gewissheits-Dränge erzeugen autonome Motivation |
| **Emotion Dynamics** | Alle MicroPSI-Variablen laufen als diskrete DGL weiter |
| **Episodisches Gedächtnis** | Ähnlichkeitsabruf mit Forgetting Curve, persistent als JSON |
| **ANSI-Dashboard** | Farbige Balken, MCTS-Baum (2 Ebenen), Aktions-Ranking, Entscheidungshistorie |
| **Keine externen Pakete** | Nur Python-Standardbibliothek (`math`, `random`, `json`, `collections`) |

---

## Architektur

```
┌──────────────────────────────────────────────────────────────────┐
│                     MicroPSIAIXIAgent                            │
│                                                                  │
│   EpisodicMemory          EmotionDynamics                        │
│   (Forgetting Curve) ←──→ (Arousal, Competence, Certainty …)    │
│          ↕                        ↕                              │
│   DirichletTransitionModel ←────→ MCTS                           │
│   (Bayes-Posterior,         (UCB1, Rollout, Backprop,            │
│    Solomonoff-Prior,         Discount γ=0.92)                    │
│    Entropie)                      ↓                              │
│                         Entscheidung: argmax Q + intrinsic       │
│                                   ↓                              │
│                         Dashboard (ANSI-Terminal)                │
└──────────────────────────────────────────────────────────────────┘
```

### Klassen-Übersicht

| Klasse | Datei | Aufgabe |
|--------|-------|---------|
| `DirichletTransitionModel` | `micropsi_aixi_v3.py` | Bayes'sches Weltmodell |
| `MCTSNode` | `micropsi_aixi_v3.py` | Knoten im Suchbaum |
| `MCTS` | `micropsi_aixi_v3.py` | 4-Phasen Monte-Carlo-Suche |
| `EmotionDynamics` | `micropsi_aixi_v3.py` | MicroPSI-Emotionsdynamik |
| `EpisodicMemory` | `micropsi_aixi_v3.py` | Episodisches LTM mit Forgetting |
| `Dashboard` | `micropsi_aixi_v3.py` | ANSI-Terminal-Visualisierung |
| `ProgressBar` | `micropsi_aixi_v3.py` | Farbiger Fortschrittsbalken |
| `MicroPSIAIXIAgent` | `micropsi_aixi_v3.py` | Haupt-Orchestrierung |

---

## Installation & Start

### Voraussetzungen

- Python **3.8 oder höher**
- Keine externen Pakete nötig
- Terminal mit ANSI-Farbunterstützung (Linux, macOS, Windows Terminal)

### Klonen und starten

```bash
git clone https://github.com/DEIN_USERNAME/micropsi-aixi.git
cd micropsi-aixi
python3 micropsi_aixi_v3.py
```

### Windows (falls ANSI-Farben fehlen)

```bash
# Windows Terminal oder PowerShell 7+ unterstützen ANSI nativ.
# Alternativ: pip install colorama  (nicht nötig, aber verbessert ältere cmd.exe)
python micropsi_aixi_v3.py
```

---

## Bedienung (Schritt für Schritt)

Das Programm führt dich durch 4 Phasen pro Entscheidungsrunde:

### Phase 1 — Emotionale Lage (einmalig beim Start)

Du gibst deinen aktuellen Zustand ein — danach entwickelt sich alles autonom weiter:

| Eingabe | Skala | Bedeutung |
|---------|-------|-----------|
| Erregung (Arousal) | 0.0 – 1.0 | 0 = entspannt, 1 = sehr gestresst |
| Auflösungsgrad | 0.0 – 1.0 | 0 = grobe Planung, 1 = sehr detailliert |
| Kompetenz-Drang | 0.0 – 1.0 | Wie wichtig ist es dir, etwas zu können? |
| Energielevel | 0.0 – 1.0 | 0 = erschöpft, 1 = voller Energie |
| Stresslevel | 0.0 – 1.0 | 0 = kein Stress, 1 = sehr hoch |

### Phase 2 — Ziel & Situation

```
Dein Ziel:        "Prüfung bestehen"
Aktuelle Situation: "Ich habe noch 3 Tage Zeit und bin schlecht vorbereitet"
Handlungsoptionen: 2–8 Stück (z. B. "Intensiv lernen", "Hilfe suchen", "Verschieben")
```

### Phase 3 — Autonome MCTS-Suche

Der Agent sucht **vollautomatisch** — du musst nichts eingeben. Das Dashboard zeigt:
- Fortschrittsbalken der MCTS-Simulationen (300–500 je nach Resolution Level)
- MCTS-Baumstruktur (erste 2 Ebenen mit Q-Werten)
- Emotions-Dashboard mit aktuellen Werten als Balken
- Weltmodell-Entropie und Solomonoff-Prior
- Aktions-Ranking (kombinierter Q-Wert + intrinsischer Bonus)

### Phase 4 — Feedback & Bayes-Update

```
Tatsächliches Ergebnis (-10 bis +10): 7
```

Der Agent führt danach aus:
1. **Bayes-Update**: Dirichlet-α für den beobachteten Übergang wird inkrementiert
2. **Emotions-Update**: Alle emotionalen Variablen werden per DGL aktualisiert
3. **Gedächtnis-Konsolidierung**: Episode wird mit Forgetting-Curve-Parameter gespeichert

---

## Ausgabe & Interpretation

### MCTS-Baum

```
ROOT [Besuchsanzahl=421, V̄=0.031]
├── Intensiv lernen   [Q=+0.084 N=162]  ← beste Aktion
│   ├── Hilfe suchen  [Q=+0.091]
│   └── Verschieben   [Q=+0.062]
├── Hilfe suchen      [Q=+0.051 N=143]
└── Verschieben       [Q=+0.019 N=116]
```

- **Q-Wert**: Kumulierter diskontierter Reward über den Horizont (γ=0.92)
- **N**: Anzahl der MCTS-Simulationen durch diesen Knoten

### Aktions-Ranking

```
🥇 Intensiv lernen   |████████████████░░░░| Q=+0.084  +0.21 intrinsic
🥈 Hilfe suchen      |██████████████░░░░░░| Q=+0.051  +0.18 intrinsic
🥉 Verschieben       |████████░░░░░░░░░░░░| Q=+0.019  +0.09 intrinsic
```

- Der **kombinierte Wert** ist `Q_MCTS + intrinsischer_Bonus`
- Der intrinsische Bonus kommt aus Kompetenz- und Gewissheits-Drang

### Emotions-Dashboard

```
Arousal              |████████████░░░░░░░| 0.420   ← moderate Erregung
Resolution Level     |█████████████████░░| 0.680   ← gute Planungstiefe
Kompetenz-Drang      |███████████████░░░░| 0.590
```

### Gedächtnisdatei

Das Langzeitgedächtnis wird automatisch gespeichert:

```
micropsi_aixi_memory.json
```

Du kannst diese Datei löschen, um den Agenten zurückzusetzen, oder kopieren, um ihn auf einem anderen Rechner weiterzunutzen.

---

## Technische Referenz

### Wichtige Parameter (in `MicroPSIAIXIAgent`)

| Konstante | Standardwert | Bedeutung |
|-----------|-------------|-----------|
| `N_SIMULATIONS_DEFAULT` | 300 | Basis-MCTS-Simulationen pro Entscheidung |
| `BASE_HORIZON` | 5 | Basis-Vorausschau-Horizont (wird dynamisch angepasst) |
| `BASE_DISCOUNT` | 0.92 | Diskontierungsfaktor γ |
| `N_ABSTRACT_STATES` | 8 | Anzahl abstrakter Zustände im Weltmodell |
| `alpha_prior` | 1.0 | Dirichlet-Prior-Konzentration (1.0 = uniforme Unsicherheit) |

### UCB1-Formel

```
UCB(i) = w_i/n_i  +  c · √(ln(N) / n_i)

c = 1.41 · c_factor(arousal)
c_factor = 0.5 + arousal · 1.5
```

### Dynamischer Horizont

```python
scale = resolution_level × (1 − entropy_factor × 0.7)
horizon = round(base_horizon × (0.4 + scale × 0.8))
horizon = max(1, horizon)
```

---

## Einschränkungen

- **Keine echte AIXI-Implementierung**: AIXI ist unberechenbar. Dies ist eine informierte Approximation — lehrreich und nützlich, aber kein theoretisches Optimum.
- **Abstraktes Zustandsmodell**: Der interne Zustandsraum hat nur 8 diskrete Zustände. Für komplexe Realwelt-Probleme wäre ein kontinuierliches Modell nötig.
- **Manuelle Belohnungseingabe**: Das tatsächliche Feedback wird vom Benutzer eingegeben. Eine automatische Sensorkopplung wäre für autonome Agenten nötig.
- **Keine parallele Suche**: MCTS läuft singlethreaded. Für schnellere Suche wäre `multiprocessing` denkbar.

---

## Literatur

| Werk | Relevanz |
|------|----------|
| Hutter, M. (2000). *A Theory of Universal Artificial Intelligence based on Algorithmic Complexity*. | Originale AIXI-Theorie |
| Hutter, M. (2004). *Universal Artificial Intelligence*. Springer. | Vollständige AIXI-Ausarbeitung |
| Dörner, D. (1999). *Bauplan für eine Seele*. Rowohlt. | MicroPSI-Grundlage |
| Bartl, C. & Detje, F. (2003). *MicroPSI: A cognitive architecture for intelligent agents.* | MicroPSI-Implementierung |
| Solomonoff, R.J. (1964). *A formal theory of inductive inference.* Information and Control. | Solomonoff-Prior |
| Browne, C. et al. (2012). *A survey of Monte Carlo tree search methods.* IEEE TCIAIG. | MCTS-Überblick |
| Shannon, C.E. (1948). *A mathematical theory of communication.* Bell System Technical Journal. | Entropie / Informationsgewinn |
| Ebbinghaus, H. (1885). *Über das Gedächtnis.* | Forgetting Curve |

---

## Lizenz

MIT License — frei verwendbar, veränderbar und weiterzugeben mit Quellenangabe.

```
Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
```
