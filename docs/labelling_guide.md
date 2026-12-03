# Labelling Guide: Construction & Workplace Accident Narrative Extraction

This guide defines the 4-field extraction schema used by human annotators, baseline models, and open-weight LLMs to turn OSHA accident narratives into structured records.

**Important rule for annotators:** Label strictly from the narrative text (`Abstract Text`). Do **not** inspect OSHA's coded columns (`Event type`, `Nature of Injury`, `Human Factor`, etc.) during annotation so the test set remains an independent, unbiased benchmark.

---

## 1. Field Overview

| Field | Type | Cardinality | Allows Unknown / None? |
| :--- | :--- | :--- | :--- |
| `cause` | Controlled enum | Single label | `other_unclear` |
| `activity` | Controlled enum | Single label | `other` |
| `equipment_normalized` | Controlled list | 1 to 5 tags (comma-separated in CSV) | `none` |
| `equipment_text` | Free text (short) | Short phrase (<= 120 chars) | `none` |
| `missing_control` | Controlled enum | Single primary label | `not_determinable` |

---

## 2. `cause` (Single Label — Aligned with OSHA Fatal Four)

Choose the **direct physical mechanism** that caused the injury or fatality.

### Values, Definitions, and Examples

1. **`fall_from_height`**
   - *Definition:* Worker falls from an elevated surface (roof, ladder, scaffold, aerial lift, floor opening, steel beam, truck bed) to a lower level.
   - *Example 1:* "Employee #1 was installing shingles on a two-story roof, slipped near the eave, and fell 22 feet to the concrete driveway."
   - *Example 2:* "While descending a 10-foot fiberglass stepladder, the worker lost balance and fell 6 feet onto the slab."

2. **`fall_same_level`**
   - *Definition:* Worker slips, trips, or collapses onto the same walking/working level (wet floor, rebar trip, uneven ground) without dropping to a lower elevation.
   - *Example 1:* "Walking across a wet concrete slab, the worker slipped on pooling water and fractured his hip on the floor."
   - *Example 2:* "Employee tripped over an electrical extension cord on the ground level and struck his head on a pallet."

3. **`struck_by`**
   - *Definition:* Injury caused by forcible impact from a moving, falling, flying, or swinging object (falling load, flying debris, swinging crane hook, collapsing wall/beam), *excluding* road/site vehicle-travel collisions (see `vehicle_traffic_incident`).
   - *Example 1:* "A 400-lb steel beam slipped from a rigging sling and struck the worker on the shoulder."
   - *Example 2:* "While using an abrasive cut-off saw, the blade shattered and a fragment struck the employee's face."

4. **`caught_in_between`**
   - *Definition:* Worker or body part is crushed, pinched, pinned, or entangled between two objects, inside moving machinery, or buried under a trench/earth collapse.
   - *Example 1:* "The 8-foot unshored trench wall caved in, burying the plumber up to his chest."
   - *Example 2:* "While clearing a jam in a mechanical power press, the ram cycled and crushed the operator's right hand."

5. **`electrocution`**
   - *Definition:* Fatal or nonfatal electrical shock, arc flash, or contact with energized overhead power lines, panels, wiring, or defective electrical tools.
   - *Example 1:* "A painter carrying an aluminum extension ladder contacted a 7.2 kV overhead power line and was electrocuted."
   - *Example 2:* "An electrician troubleshooting a live 480V switchgear cabinet suffered severe arc-flash burns and shock."

6. **`exposure_harmful_substance_env`**
   - *Definition:* Exposure to heat/cold stress, toxic gas/fumes (CO, H2S, chlorine), oxygen-deficient confined space, chemical splash, fire, or explosion (not electrical arc).
   - *Example 1:* "Working outdoors in 102 F heat pouring asphalt, the laborer collapsed from heat stroke."
   - *Example 2:* "Vapors from solvent adhesive ignited near a pilot light, causing a flash fire that burned two workers."

7. **`overexertion_ergonomic`**
   - *Definition:* Musculoskeletal strain, sprain, hernia, or acute injury caused by lifting, pushing, pulling, carrying, or awkward repetitive posture without external impact.
   - *Example 1:* "While manually lifting a 110-lb bag of cement onto a scaffold, the mason felt a sharp pop and tore a lumbar disc."
   - *Example 2:* "Pulling heavy feeder cable through conduit overhead caused an acute rotator-cuff tear."

8. **`vehicle_traffic_incident`**
   - *Definition:* Worker is struck, run over, or injured in a collision/rollover involving a moving highway vehicle, dump truck, paver, roller, or mobile site vehicle in transit/backing.
   - *Example 1:* "A dump truck backing up in a highway work zone struck a flagger standing behind the vehicle."
   - *Example 2:* "A water truck slid off a wet haul road embankment and rolled over, pinning the driver in the cab."

9. **`other_unclear`**
   - *Definition:* Medical event unrelated to external workplace mechanism (e.g., natural cardiac arrest at desk), animal/insect sting, or narrative too vague/incomplete to assign a cause.
   - *Example 1:* "An employee walking to the break area collapsed from a suspected natural heart attack; no workplace hazard identified."
   - *Example 2:* "Worker reported severe pain and was transported to hospital; narrative gives no mechanism of injury."

### Decision Rules for `cause`
- **Primary initiating hazard vs. secondary impact (Chain of events):**
  - *Electric shock on a ladder leading to a fall:* Choose **`electrocution`** if the electrical contact initiated the event and caused the fall; choose `fall_from_height` only if the fall occurred first and contacted a wire afterward.
  - *Trench wall collapse / engulfment:* Always **`caught_in_between`** (crushed/buried by soil), not `struck_by`.
  - *Vehicle vs. Crane/Forklift:* A truck/roller/loader **driving or backing** into a worker or rolling over during travel is **`vehicle_traffic_incident`**. A **stationary** crane dropping a rigged load onto a worker is **`struck_by`**. A forklift mast/arms crushing a worker during maintenance is **`caught_in_between`**.
  - *Struck against stationary object:* If caused by a slip/trip on the same level, choose **`fall_same_level`**; if reaching into moving parts, **`caught_in_between`**; otherwise **`other_unclear`** or **`struck_by`** if an object swung/moved.

---

## 3. `activity` (Single Normalized Category)

Choose the work task the injured worker was actively performing when the incident occurred.

1. **`roofing`** — Installing, repairing, tearing off, inspecting, or carrying materials on a roof.
   - *Ex:* "Laying metal decking on a warehouse roof." / "Removing old asphalt shingles."
2. **`excavation_trenching`** — Digging trenches/footings, laying underground pipe/conduit inside an excavation, backfilling.
   - *Ex:* "Installing sewer pipe in a 7-foot trench." / "Grading a foundation pit."
3. **`scaffolding_shuttering`** — Erecting, dismantling, or working on scaffolds/falsework/formwork/shuttering.
   - *Ex:* "Erecting tubular welded frame scaffolding." / "Stripping concrete column formwork."
4. **`steel_erection`** — Connecting, bolting, welding, or decking structural steel beams/columns/rebar cages.
   - *Ex:* "Bolting structural steel girders on the 4th floor." / "Tying vertical rebar wall."
5. **`electrical_work`** — Installing, pulling, splicing, testing, or repairing wiring, panels, transformers, or power lines.
   - *Ex:* "Replacing a breaker in a 480V panel." / "Stringing overhead distribution conductor."
6. **`demolition`** — Tearing down, gutting, cutting, or dismantling existing structures, walls, or bridges.
   - *Ex:* "Sledgehammering an interior masonry wall." / "Torch-cutting an old steel bridge span."
7. **`material_handling`** — Loading/unloading, stacking, carrying, rigging on the ground, or moving materials manually or by pallet jack/forklift.
   - *Ex:* "Unloading bundles of drywall from a flatbed." / "Carrying plywood across the yard."
8. **`crane_lifting`** — Operating, rigging, signalling, or guiding a crane/hoist load in the air.
   - *Ex:* "Rigging a precast concrete panel for a mobile crane pick." / "Signalling a tower crane operator."
9. **`vehicle_operation`** — Driving, backing, flagging/spotting, or riding in trucks, dumpers, rollers, or road-work equipment.
   - *Ex:* "Driving a dump truck onto the site." / "Flagging traffic in a highway lane closure."
10. **`painting_finishing`** — Painting, plastering, stucco, drywall hanging/taping, flooring, siding, or caulking.
    - *Ex:* "Spray-painting exterior fascia from an extension ladder." / "Hanging drywall on ceiling joists."
11. **`machinery_equipment_operation`** — Operating, cleaning, unjamming, or maintaining stationary industrial/shop machinery (presses, table saws, conveyors, mixers, CNC/lathes) or hand/power tools in non-construction/shop settings.
    - *Ex:* "Operating a 400-ton mechanical power press." / "Clearing a wood jam on a table saw."
12. **`other`** — General inspection, walking/commuting on site, security/office/kitchen/agricultural/utility tasks not fitting above, or unclear.
    - *Ex:* "Walking between site trailers." / "Poultry plant ammonia leak inspection."

*Decision rule:* If a worker is **painting on a scaffold**, prefer **`painting_finishing`** (the trade task) unless they are actively **erecting/dismantling** the scaffold (`scaffolding_shuttering`). If **operating a crane** to lift steel beams during erection, prefer **`crane_lifting`** for rigging/hoisting and **`steel_erection`** for connecting beams at height.

---

## 4. `equipment_involved`

Record **both**:
- `equipment_normalized`: 1 to 5 tags from the list below (comma-separated in the CSV template). Use `["none"]` alone if no equipment/tool/surface feature was involved.
- `equipment_text`: Short exact noun phrase from the narrative (e.g., `"24-ft aluminum extension ladder"`, `"400-ton mechanical power press"`, or `"none"`).

### Controlled Tags (2 examples each)
- `ladder`: extension ladder, stepladder
- `scaffold_platform`: tubular frame scaffold, scissor lift / boom lift
- `crane_hoist`: mobile crane, chain hoist / gantry crane
- `forklift_loader`: warehouse forklift, skid-steer / front-end loader
- `excavator_trencher`: backhoe / hydraulic excavator, trenching machine
- `truck_vehicle`: dump truck, pickup / flatbed / asphalt paver
- `power_tool_saw`: circular saw / table saw, handheld drill / angle grinder
- `industrial_machine_press`: mechanical power press, conveyor / wood router / mixer
- `electrical_line_panel`: 7.2 kV overhead power line, 480V switchgear panel
- `roof_opening_edge`: unguarded skylight, roof eave / floor opening
- `formwork_shoring`: concrete wall formwork, wooden trench shore / jack post
- `welding_torch`: oxy-acetylene cutting torch, MIG welder
- `ppe_harness`: body harness / lanyard (when central to event/failure), respirator
- `other`: pressure vessel, fireworks charge, chemical drum, hand hammer
- `none`: no equipment involved (e.g., heat stroke while walking, natural cardiac event)

---

## 5. `missing_control` (Single Primary Preventive Control)

Identify the **single most direct preventive control** whose absence or failure enabled the incident, based *only* on facts stated or strongly implied by the narrative. Use **`not_determinable`** when the narrative omits the circumstances (e.g., an unwitnessed fall or medical collapse).

1. **`guardrail_fall_arrest`** — Guardrails, hole/skylight covers, personal fall arrest harness & tie-off, safety nets.
   - *Ex:* Unprotected roof edge fall; unguarded floor opening; scissor lift without guardrails latched.
2. **`trench_shoring`** — Trench box/shield, hydraulic shoring, benching, or sloping excavation walls.
   - *Ex:* Collapse of a vertical 7-foot unshored trench wall; spoil pile too close to trench edge.
3. **`lockout_tagout`** — De-energizing, locking/tagging out, blocking stored hydraulic/mechanical energy before clearing jams or servicing.
   - *Ex:* Clearing a conveyor/press jam while power remained on; servicing loader arms without blocking.
4. **`insulation_deenergising`** — De-energizing overhead lines, maintaining minimum clearance, insulated sleeves/gloves, GFCI/grounding.
   - *Ex:* Aluminum ladder touching live overhead power line; working on energized 480V panel without insulated barriers.
5. **`machine_guarding`** — Point-of-operation guards, light curtains, blade guards, two-hand controls during normal production operation.
   - *Ex:* Hand enters unguarded point of operation of a mechanical power press or unguarded table saw blade.
6. **`ppe`** — Hard hat, safety glasses/face shield, respirator/SCBA, arc-flash suit, cut-resistant gloves (when engineering controls alone aren't the issue).
   - *Ex:* Grinding concrete without eye/face protection; entering toxic tank without supplied-air respirator.
7. **`barricade_exclusion_zone`** — Exclusion zones under suspended loads, warning tape, wheel chocks, swing-radius barricades.
   - *Ex:* Worker walks directly beneath a suspended crane load or inside excavator swing radius.
8. **`signaller_spotter`** — Dedicated spotter/flagger, backup alarm/camera protocol for reversing vehicles or blind crane lifts.
   - *Ex:* Dump truck reverses over worker on site with no spotter present.
9. **`training_supervision`** — Safe work procedure, ladder/tool training, heat-stress acclimatization/hydration plan, competent-person oversight.
   - *Ex:* New trainee instructed to bypass procedure; no heat-rest-water protocol in 105 F heat.
10. **`inspection_maintenance`** — Pre-use inspection, repairing defective brakes/rigging/planks/scaffold ties.
    - *Ex:* Corroded wire-rope sling snaps during pick; rotten scaffold plank breaks under worker.
11. **`other`** — Clear missing control not listed above (e.g., fire watch/hot-work permit, ventilation/gas testing, load securing).
    - *Ex:* Welding near flammable vapors without gas testing or hot-work permit.
12. **`not_determinable`** — Narrative does not give enough detail to determine what control was missing.
    - *Ex:* "Employee was found unconscious at the bottom of stairs; no witnesses." / Natural cardiac arrest.

### Edge-Case Tie-Breakers for `missing_control`
- **Production operation vs. Maintenance/Jam-clearing:** If the worker is *operating* an unguarded press/saw, pick **`machine_guarding`**. If the worker is *clearing a jam, cleaning, or repairing* a machine that unexpectedly cycles, pick **`lockout_tagout`**.
- **Electrical work vs. Non-electrical worker hitting overhead line:** Both map to **`insulation_deenergising`** if the primary failure is live/uninsulated electrical energy; use **`lockout_tagout`** only when servicing/repairing equipment that was supposed to be locked out.
- **Trench collapse:** Always **`trench_shoring`** (even if training was also weak).
- **Roof / scaffold fall:** Always **`guardrail_fall_arrest`** unless the narrative explicitly states a **broken/rotten plank or failed anchor** (`inspection_maintenance`) or **unsecured ladder slipping** (`inspection_maintenance` or `training_supervision`).
- **Do not over-infer:** If an abstract only says *"Worker fell 15 feet from a ladder and died; no witnesses"*, choose **`not_determinable`** rather than guessing whether the ladder was defective or misused.

---

## 6. Labelling Workflow & Files

1. Fill all **150** blinded rows in [`labelling/150_labels_template.csv`](../labelling/150_labels_template.csv) using only `narrative` and save as `labelling/my_150_labels.csv`.
2. Have a second annotator independently label the **50** overlapping rows in [`labelling/50_second_labeller_template.csv`](../labelling/50_second_labeller_template.csv) and save as `labelling/second_labeller_50.csv`.
3. Compute inter-annotator agreement (`%` agreement, Cohen's $\kappa$, and disagreement list):
   ```bash
   python -m src.agreement
   ```
4. Canonical schema definitions and Pydantic validators live in [`src/schema.py`](../src/schema.py).
