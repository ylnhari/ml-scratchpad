# Build: "The Transformer in 3D" (one self-contained HTML page, prototype)

Repo: C:\Users\ylnha\Projects\ml-scratchpad (github.com/ylnhari/ml-scratchpad). Do NOT edit any existing page, pages.json, AGENTS.md or main.
1. You are in the worktree ..\ml-scratchpad-tf3d on branch transformer-3d (this file came with it). Work only there.
2. Create ONE new file: `transformer-3d/index.html` (single file, no build step). Nothing else.
3. Serve the worktree root: `python -m http.server 8768 --bind 127.0.0.1` (keep it running) so it opens at http://127.0.0.1:8768/transformer-3d/
4. Commit index.html on branch transformer-3d and `git push origin transformer-3d`. Do NOT merge, do NOT open a PR, do NOT delete BRIEF.md. Report the commit hash.

## Goal
A Branch Education style 3D explainer of a full decoder-only transformer (GPT style), end to end, on a TINY toy model so every matrix is readable on a laptop. Two modes:
- **Watch**: plays like a video. Text first, text shrinks into tokens, then the camera flies to each component in turn, one in focus at a time, with the connections coming in from the previous component and going out to the next visibly lit (glowing tubes with particles flowing). Play / Pause / Back / Next / step dots / speed (0.5×, 1×, 2×).
- **Explore**: pick any component (click it in the scene, click its title, or from a grouped dropdown with ‹ › buttons). Camera flies there. A panel shows: INPUT tensor(s) (name, shape, real values in a small table), the OPERATION (formula + one plain sentence), OUTPUT tensor(s) (name, shape, values). Phase buttons "1 Input · 2 Transform · 3 Output" scrub that component's animation (Input = only inputs shown, Transform = plays the animation, Output = result shown). Hovering any 3D cell shows a tooltip like `Q[cat, 5] = 0.41`; hovering a table cell highlights the matching 3D cell. In and out tubes of the selected component are highlighted.

## Look (quality bar = existing matmul-cube-3d/index.html in this repo; read it first and copy its studio look)
- three.js 0.187.0 from jsDelivr via an import map exactly like matmul-cube-3d/index.html (including the three.core.js -> three.core.min.js remap).
- Copy the INLINED RoomEnvironment and RoundedBoxGeometry blocks from kv-cache-3d-prototype/index.html (the addon files fail to load in Hari's Chrome; do not import them from the CDN). OrbitControls import is fine.
- ACES tone mapping, PMREM room environment, soft key light with shadow following the camera target, cool rim light, dotted studio floor that follows the camera, a shadow catcher.
- Dark theme by default (bg #0b0d13 to #181c26 radial), Light toggle (store in localStorage key 'tf3d-theme').
- Every matrix is an InstancedMesh of rounded tiles (cell pitch 0.36, tile 0.30) standing up as a wall facing the camera on a subtle rounded backplate tinted by its role. Tile DEPTH grows with |value| (0.06 to 0.40) so values read as relief at the 3/4 camera angle. Tile COLOUR = diverging by value / that matrix's max |value|: negative #5b7cff, zero grey (#4a5266 dark / #cfd5e0 light), positive #ffb347.
- Role tints (backplate + name label colour): embedding #a78bfa, position #34d3c9, query #4ade80, key #c084fc, value #f472b6, attention scores/weights #60a5fa, learned weights #94a3b8, activations #e2e8f0, feed-forward #fb923c, output #facc15. Weight matrices get the label suffix "learned".
- HTML labels projected from 3D (like matmul-cube-3d): under each matrix "name · R×C"; op symbols between matrices (×, =, +, softmax →, ReLU →, LayerNorm →, ÷ √4); token words as row labels left of the first 5-row matrix of a station; "head 1"/"head 2" above head halves. Only the focused station's labels show (avoid clutter); in wide views show station titles only.
- Not in focus = colours faded 60% toward the background. Camera always eases (never jumps); user can orbit/zoom any time; next step re-frames.
- Camera framing: fit the focused component's bounding box with a 3/4 view direction (0.32, 0.2, 1), margin 1.12, and shift the scene right of the info card on desktop with camera.setViewOffset (as matmul-cube-3d does). Wide components (the feed-forward one) pan within the component as its animation runs.
- "Whole model" button: overview of everything. Group labels "Input", "Layer 1", "Layer 2", "Output" above the strip.
- Phone (<=760px): card at bottom (max-height 48vh, scrolls), scene shifted up.
- Respect prefers-reduced-motion (no fly, jump to end states). If three.js fails to load in 9 s, show a short message instead of an empty stage.
- No external fonts, no images, no other libraries.

## The toy model (compute it for real in JS; show 2 decimals everywhere)
- VOCAB (12): the, cat, sat, on, mat, a, dog, ran, red, big, ".", and. Input text "the cat sat on the" -> ids [0,1,2,3,0]. T=5, d_model=8, heads=2 (d_head=4), FFN width 16, layers=2, no biases.
- Seeded RNG (mulberry32, seed 20261213) + Box-Muller. Round every WEIGHT to 2 decimals before use. Generate in this order: E (12×8, std 0.9); then for layer 1 and 2: W_Q, W_K, W_V (8×8, std 0.55), W_O (8×8, std 0.45), W1 (8×16, std 0.5), W2 (16×8, std 0.35).
- Positions P (5×8): sinusoidal, P[p][2i]=sin(p/10000^(2i/8)), P[p][2i+1]=cos(same).
- X = E[ids]; H0 = X + P.
- Layer (post-norm, as in the 2017 diagram): Q=H·W_Q, K=H·W_K, V=H·W_V; per head h: Q_h,K_h,V_h = column slices; S_h = Q_h·K_hᵀ / √4; causal mask (column > row is masked); A_h = row softmax over unmasked cells (masked = 0); Z_h = A_h·V_h; Z = [Z_1 | Z_2]; O = Z·W_O; R1 = H + O; H1 = LayerNorm(R1) (no gamma/beta, eps 1e-5); Pre = H1·W1; Act = ReLU(Pre); F = Act·W2; R2 = H1 + F; Hout = LayerNorm(R2).
- Output: h = last row of layer-2 Hout; W_U = Eᵀ (weight tying); logits = h·Eᵀ (12); probs = softmax.
- Make the toy predict "mat": "mat" (id 4) is not in the input, so after the forward pass set E[4] = h · (z / |h|²) where z = ln(0.62/0.38 · Σ_{v≠4} exp(logit_v)); round E[4] to 2 decimals; recompute logits. P(mat) ≈ 0.6. Say on the page: weights are random (seeded); only the "mat" embedding is set so this toy predicts it; a trained model learns that.

## Layout
All components ("stations") sit left to right along +x on one strip, 4.5 units apart, centred around y=0, floor at y=-6.5. Inside a station (x relative to station start):
1. tokenize: 5 word chips (rounded slabs with canvas-text planes). At t=0 they read as one big plain sentence; animation: chip backgrounds fade in, chips separate, "id 0" etc labels appear under each.
2. embed: E (12×8, rows labelled with the vocab) at x=0; X (5×8) at x=4.6. Animation: rows of E for ids [0,1,2,3,0] glow and copies fly into X rows one by one (note "the" twice = same row).
3. positions: X + P = H0 (three 5×8, x=0, 3.7, 7.4).
4-11 Layer 1, 8 stations:
   a. qkv: H at x=0,y=0; W_Q/W_K/W_V (8×8) at x=4.4, y=+3.5/0/-3.5; Q/K/V (5×8, gap between head halves) at x=8.6 same y. Short inner tubes from H to each W.
   b. scores: per head row (y=+2.1 head 1, -2.1 head 2): Q_h (5×4) x=0, K_hᵀ (4×5) x=2.6, S_h (5×5) x=5.4. Masked cells end as grey ghosts ("future: blocked").
   c. softmax: S_h x=0 -> A_h x=3.8 per head. Note "each row adds to 1".
   d. weighted sum: A_h x=0 × V_h (5×4) x=2.7 = Z_h (5×4) x=5.3 per head.
   e. concat + W_O: Z_1 (y=+1.4) and Z_2 (y=-1.4) at x=0 fly together into Z (5×8) at x=3.6; × W_O (8×8) x=7.3 = O (5×8) x=11.
   f. add & norm: H x=0 + O x=3.7 = R1 x=7.4, LayerNorm -> H1 x=11.6.
   g. feed-forward: H1 x=0 × W1 (8×16) x=4.9 = Pre (5×16) x=11.3, ReLU -> Act (5×16) x=18, × W2 (16×8) x=23.2 = F (5×8) x=27.1. Negatives turn flat grey zeros in Act.
   h. add & norm: H1 + F = R2 -> LayerNorm -> Hout (same layout as f).
12-19 Layer 2: same 8 stations, its own weights.
20. unembed: Hout (5×8, last row highlighted, others faded) x=0; its last row flies to h (1×8) x=3.6; × W_U = Eᵀ (8×12, columns labelled with words) x=7.1 = logits (1×12, words above columns) x=12.3.
21. next token: logits -> softmax -> 12 probability bars (height ∝ p, word labels under, % on top, winner glows) ; above them the chips "the cat sat on the" and a new "mat" chip flies from the winning bar to the end of the sentence.
Tubes (TubeGeometry, radius 0.05, MeshBasic, transparent) connect each station's output matrix (right edge) to the next station's input matrix (left edge), plus ARCS over the top for skips: layer input -> add&norm f (residual), H1 of f -> add&norm h (residual), V of qkv -> weighted sum (value path), Q and K of qkv -> scores. ~6 bright particles flow along every tube touching the focused station; other tubes faint (opacity ~0.15).
Generic output animation: output rows build one by one (tile scale 0->1, ease out) while the matching input row and the weight matrix glow — "one token row in, one row out".
Before a station is reached in Watch mode, its inputs and outputs are hidden (only learned weights stand there, faint), so the model visibly fills up as the video runs; stations already passed stay complete.

## Watch steps (15) — card shows "Step n of 15", group (Input / Layer 1 / Layer 2 / Output), title, 2-3 short sentences, one formula line, and an "Inspect this part" button that jumps to Explore on that station
1 A sentence goes in (tokenize at t=0): "A transformer reads text and predicts the next word. Ours reads 'the cat sat on the'. It is a tiny toy (12 words, 8 numbers per word, 2 attention heads, 2 layers) so every matrix fits on screen."
2 Text becomes tokens: "The tokenizer cuts the text into tokens and looks each up in a fixed vocabulary, giving one ID per token. Real models have about 100,000 subword tokens; ours has 12 words."
3 Each ID picks a row of the embedding table: "The embedding table E has one learned row of 8 numbers per vocabulary word. Five IDs pull out five rows: X is 5 × 8. Both 'the's get the same row."  X = E[ids]
4 Add where each token sits: "Attention ignores order, so a position vector is added to each row. Now the two 'the's differ: one sits at position 0, the other at 4."  H = X + P   (dim note: sine/cosine positions from the 2017 paper; most new models rotate Q and K instead, called RoPE)
5 Query, key and value: "Three learned 8 × 8 matrices turn every token into a query (what am I looking for), a key (what do I offer) and a value (what do I pass on). Each is cut into 2 heads of 4 numbers."  Q = H·W_Q, K = H·W_K, V = H·W_V
6 Queries meet keys: "In each head every query is compared with every key (a dot product): a 5 × 5 table of how well token i matches token j, divided by √4 = 2. Grey cells are the future: a token may only look at itself and earlier tokens (the causal mask)."  S = Q_h·K_hᵀ / √4
7 Scores become weights: "Softmax turns each row into positive weights that add up to 1. Blocked cells get 0."  A = softmax(S)
8 A weighted mix of values: "Row i of A says how much token i takes from each earlier token's value. Each head gives a 5 × 4 result."  Z_h = A_h·V_h
9 Join the heads, then mix: "The two heads sit side by side again (5 × 8), and a learned W_O mixes them."  O = [Z_1 | Z_2]·W_O
10 Add and normalize: "The attention output is added back to the block's input (the residual arc) and each row is rescaled to mean 0, spread 1 (layer normalization)."  H₁ = LayerNorm(H + O)  (dim: GPT-2 and Llama normalize before each part instead)
11 The feed-forward network: "Each token on its own: widen to 16 numbers, set negatives to 0 (ReLU), squeeze back to 8. Tokens don't talk here; most of a model's parameters live here."  F = ReLU(H₁·W₁)·W₂
12 Add and normalize again: "That completes one transformer block: 5 × 8 in, 5 × 8 out."  H_out = LayerNorm(H₁ + F)
13 Stack another block: camera shows all of Layer 2 at once while its 8 stations build in sequence. "Layer 2 repeats the same 8 steps with its own weights on layer 1's output. Real models stack 30 to 120 blocks."
14 Score every word: "Only the last row predicts what comes next. It is multiplied by the embedding table turned on its side (8 × 12): one score, a logit, per word. Reusing E here is called weight tying."  logits = h·Eᵀ
15 Pick the next word: "Softmax turns the 12 scores into probabilities. The top one, mat, joins the text, and the whole model runs again for the next word."  (dim: weights are random; only the 'mat' embedding is set so this toy predicts it)
Timing at 1×: camera fly 1.3 s, component animation ~3.5 s, hold 2.5 s, then next (only while playing). Pause freezes everything mid-animation. Start paused on step 1 with a pulsing Play button. Keyboard: Space play/pause, ←/→ step, Esc leaves Explore selection. URL hash #step-N and #part-<id> deep links.

## Explore panel content per component
Title, one-sentence "what it does", phase seg, INPUT tables, an operation box (formula + shapes, e.g. "(5 × 8) · (8 × 8) → (5 × 8)"), OUTPUT tables. Activation tables open; learned-weight tables inside a collapsed <details>. Tables: mono 10.5px, row headers = token words for 5-row tensors (else index), column headers = index (or words for logits/W_U), cell background lightly tinted by value, masked cells "–". Wide tables scroll sideways inside the card.

## Below the stage (short reading section)
"How to use" (3 bullets), "The toy model" (sizes, random seeded weights, mat note, post-norm, no biases), "Why 3D here" (one camera path through the whole model, zoom into any part without losing where it sits). Footer: "Prototype for ML Scratchpad. Drawn with three.js in your browser."

## Expose for testing
window.__tf = { steps, stations, go(stepIndex), select(stationId), advance(seconds) /* runs the animation clock + camera synchronously */, model /* all computed tensors */ }.

## Before you report
Open http://127.0.0.1:8768/transformer-3d/ in a browser, check no console errors, play all 15 steps, try Explore on 3 components, light theme, and a 390 px wide window. Print a self-check: the predicted word and its probability, and each row of every A_h summing to 1.
