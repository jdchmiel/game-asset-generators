#!/usr/bin/env bash
# File the Shadow of Ultamite Death content backlog as beads issues so subagents
# can claim individual spells / weapons / systems over time.
# Format: TITLE | DESCRIPTION | priority
set -u
cd "$(dirname "$0")/.." || exit 1


create() { # $1 title, $2 desc, $3 priority
  bd create "$1" -d "$2" --type task -p "${3:-3}" >/dev/null 2>&1 \
    && echo "ok: $1" || echo "FAIL: $1"
}

# ---------------------------------------------------------------- spells
# Spell count target from the brief: "Invent 20 or so more spells". Each entry
# names its mechanical identity and the registry it lands in, so a subagent can
# implement one without deciding the whole spell system.
while IFS='|' read -r name desc prio; do
  [ -z "${name// /}" ] && continue
  create "spell: ${name}" "Add ${name} to the dot game spell registry (games/dot: spells.js + fx). Every spell needs: mana-or-limited-charge cost, learn source, travel/fx, hit behaviour, sfx, and a karma tag if it harms innocents. ${desc}" "${prio}"
done <<'EOF'
Ember Dart | Tier 1 starter projectile sold by the time-travel friend. Slow flame bolt, small burn over time, generous homing so a kid can land it. | 2
Frost Needle | Tier 1. Slows the target for 4s; two hits freeze solid for 2s. Frozen enemies can be shattered by a melee hit for a satisfying one-shot. | 2
Spark Lash | Tier 1. Short-range arc that chains to up to 3 enemies, half damage per jump. Best in crowds, worst vs the lone rival. | 2
Pebble Shot | Tier 1. Silent kinetic flick, zero mana, no karma hit. The spell you use when you must not wake the street. Counters the spell-ammo economy by always being available. | 2
Smoke Veil | Tier 2. 6s concealment, enemies lose track but do not go blind. Should break on attack so it is a reposition tool, not a stealth win button. | 2
Iron Skin | Tier 2. 8s damage reduction, stackable once. Pairs with the kanabo/shield enemies. | 2
Leap Wind | Tier 2. One extra mid-air jump and a short air dash. MUST be tuned with the wall-run and mantle work so the three traversal verbs share one momentum model. | 1
Sand Blind | Tier 2. Cone that blinds for 3s, disabling enemy attacks but not movement. Strong vs archers and guns. | 2
Thread Cut | Tier 2 signature ninja wire. Silent trip that knees enemies; does not kill, so it stays karma-clean. | 2
Echo Step | Tier 3. Drops a decoy that draws aggro for 6s and pops when hit. Teaches the player to redirect patrols. | 2
Leech Whisper | Tier 3, karma-negative. Drains health; killing innocents with it is a big infamy hit. | 2
Grave Call | Tier 3, karma-negative. Raises one nearby corpse as a temporary ally. Interacts with the zombie factions in the later levels. | 2
Sun Lance | Tier 3. Piercing light beam, bonus damage vs ghouls and dragons. The obvious answer to a torch-lit street fight. | 2
Storm Call | Tier 4. Lightning strikes a targeted area 5 times over 3s. Expensive, dramatic, weak indoors so level geometry matters. | 3
Stonebulwark | Tier 4. Raises a temporary wall that blocks movement AND projectiles. Test against the enemy guns so it does not trivialize them. | 3
Blood Price | Tier 4, karma-negative. Trades health for a large burst. Deepens the bad-path build. | 3
Shadow Anchor | Tier 4. Teleport to a targeted shadow or silhouette. The coolest movement spell; must be raycast-checked so it cannot throw the player into geometry. | 1
Mirror Image | Tier 5. 3 clones that mimic the last 2s of player movement and shatter on contact. | 3
Chrono Nudge | Tier 5. 4s of local slow-mo for everything but the player, charged by perfect dodges so it rewards skill rather than coins. | 2
Coin Sense | Utility, cheap. Reveals hidden merchants, buried coins, and the rival's hidden doors for 20s. Directly supports the secret-shop and rival-follow quests, so it must exist early. | 1
Door Sigil | Utility, expensive, sold only by a secret merchant. Marks the one door the rival ninja opens for 60s. Gate-adjacent to the rival quest: the quest must ALSO be completable by pure observation, this is the shortcut, not the only way. | 1
Nine Lives | Secret merchant, very expensive. Survive one death per level. | 3
Dragon's Bargain | Secret merchant, very expensive, heavily karma-negative. One dragon breath per level that wipes an area and burns NPCs too. | 3
Ten Thousand Blades | Secret merchant, very expensive. Screen-wide blade storm for 5s. Needs a cheap shader/particle implementation, not 500 meshes. | 3
Soul Harvest | Secret merchant, very expensive, evil-path. Instantly kills every enemy below 25% health, friendlies included. The bad-path payoff spell. | 3
God-Killer Seal | Secret merchant, insanely expensive. One enormous single hit sized for the big bad and the rival. The anti-frustration purchase for a hard boss. | 3
Second Sunset | Secret merchant, insanely expensive, quest-critical. Rewinds the last 10s of player state. ALSO the spell that must be one possible answer to the ending cliffhanger (time machine broken). | 1
Chrono Mending | Quest-only, never sold. Learned from the time-travel friend in the final chapter. Required for the "time machine repaired" ending; the rival's betrayal at the cutscene is what makes it ambiguous. | 1
EOF

# ---------------------------------------------------------------- weapons
while IFS='|' read -r name desc prio; do
  [ -z "${name// /}" ] && continue
  create "weapon: ${name}" "Add ${name} to the dot game weapon registry (games/dot: weapons.js). Needs: attack windup/active/recovery frames, reach, damage, combo or special motion, ammo model if any, draw/holster animation slot on the shared humanoid rig, sfx, and hit-stop. Reuse the cave-crawler weapons.js structure (SHOP_LIST-style data-driven table) rather than inventing a new one. ${desc}" "${prio}"
done <<'EOF'
Katana | Starter. 3-hit light combo with the third hit a wide finisher. THE feel-defining weapon; the greybox katana-feel spike (windup, hit-stop on connect, camera kick) covers this one. | 1
Kuna | Thrown, silent, infinite-ish supply at low damage. The silent-ranged option so stealth has an answer that is not a spell. | 2
Bo Shuriken | Thrown, louder than a kuna, bounces once off walls. Risk/reward vs kuna. | 2
Kusarigama | Chain-sickle. Mid-range horizontal sweep that hits around corners and can pull a shield off its owner. Hardest animation in the set; needs secondary bone or ribbon sim. | 3
Nodachi | Slow two-handed greatsword. Huge damage, breaks stances, punishes spam. | 3
Tonfa (paired) | Fast dual-bludgeon, short reach, and a block that parries a single hit if timed. The defensive melee answer. | 3
Blowgun | Silent kill from range with limited darts, requires a target unaware of the player. The pure-stealth weapon. | 3
Tanegashima Matchlock | RARE. The only enemy-usable gun in the game, dropped by an enemy who carried it: keep the brief's rule that guns are the player's rarity by making it a low-drop-rate trophy with slow reload and loud aggro. | 2
Makibishi Caltrops | Throwable area denial that slows and can make enemies stumble. Cheap and crowd-control. | 3
Smoke Bomb | Throwable instant concealment, weaker and shorter than the Smoke Veil spell so both stay distinct. | 3
Flame Pot | Throwable that leaves a burning ground patch. Reads medieval, doubles as area denial. | 3
Kanabo | Ogre club. Slow, breaks shields and doors, one-shot vs ghouls. Feels stolen from an oni. | 3
Yumi War Bow | Slow draw, high damage, arrow drop-over-distance. Loud, and arrows can be reclaimed from corpses so it has an ammo loop. | 3
Hook and Rope | Traversal tool, not a weapon. Assist a mantle or arrest a wall-run slide. Must interlock with the mantle/wall-run momentum model. | 2
EOF

# ---------------------------------------------------------------- systems
create "game: traversal model (mantle + wall-run + momentum)" "One momentum model for all three verbs so they feel like one movement system: Fortnite-style mantle with ledge probing and automatic step-up, brief wall-run with a velocity floor, and wall-to-wall jumping that PRESERVES momentum so a player who chains them gains speed. No precedent exists anywhere in the kids-games repo (verified: zero mantle/wall-run implementations), so this is greenfield. Port caveat: cave-crawler collision is Box3-vs-cylinder -- ledge probes need raycasts downward and forward. Highest-risk single item in the game; spike it with greybox geometry before any art exists." 1 2>/dev/null
create "game: karma / infamy and NPC hostility" "Coins are dropped by people; killing innocents for fun must work as a play path. Implement an infamy value that makes NPCs flee then hostile, changes shop prices and availability, gates secret merchants toward the bad path, and is visible to the player. Include the reverse: good-path NPCs giving hints about the rival. Keep it data-driven so levels can opt in." 1 2>/dev/null
create "game: rival ninja stalker system" "The secret rival ninja who hunts the player. Needs: spawn/scheduling rules, a follow-but-never-attacked-through-a-door-only-he-opens behaviour, observable tell so the player CAN notice and tail him, guard-fight scene he interrupts or causes, huge reward for completing it, and full killability EARLY which must not break the ending. If he dies early the final cutscene must branch (see endings bead)." 1 2>/dev/null
create "game: hub NPC - time-travel friend supply vendor" "Return-to-base loop: the time-travel friend resupplies spell ammo and sells basics. Needs dialogue, a shop surface, chapter gating, and a scripted position in the final cutscene where the rival stabs him." 1 2>/dev/null
create "game: secret / hidden merchants" "Hidden merchants selling expensive insane spells. Needs placement rules (off the critical path, reward exploration or Coin Sense), a discoverable-but-not-marked presentation, per-merchant inventories tied to the secret-merchant spell list, and karma gating." 2 2>/dev/null
create "game: quest / mission registry" "Data-driven mission registry for the place-based campaign: objectives, tracker UI, chapter gating, reward tables, and the ability for one quest to be completed by observation alone (the rival door) as well as by item shortcut. Model on the repo's existing data-driven tables (boomper SHOP_LIST, popper-fps waves.js) rather than inventing a new pattern." 1 2>/dev/null
create "game: save / progress system" "No save system exists anywhere in the kids-games repo (verified: only localStorage high-score keys). Needs checkpoint saves of player state, inventory, karma, completed quests, discovered merchants, and which ending was reached so game .2 can read it. Must survive page reload; decide localStorage vs IndexedDB and keep it testable headless." 1 2>/dev/null
create "game: endings and final cutscene" "Two endings, both leading into game .2: (A) friend dies, (B) time machine broken. The rival stabs the friend in the cutscene; player state (rival alive or killed early, Chrono Mending vs Second Sunset known) selects the branch. No cutscene system exists in the repo, so this needs one: non-interactive camera path, scripted animation on the shared rig, skippable, and it must not require assets that do not exist yet (greybox first)." 1 2>/dev/null
create "game: level set (places, not rooms)" "The brief asks for lots of LEVELS as places (OvO / funny shooter shape), late-medieval plus fantasy: torch-lit street, castle outer works, caves with ghouls, village, temple, dragon roost, plus time-travel variations. Reuse cave-crawler's ASCII-grid level format and legend. Budget the count explicitly and make each place visually distinct since the whole pitch is 'places not rooms'." 2 2>/dev/null
create "game: enemy roster (ghouls, zombies, guards, dragon)" "Needs: street guards (melee+shield), ghouls (fast, swarm), zombies (slow, tanky), a dragon set-piece. Each needs a shared-rig animation set, a solidity profile matching cave-crawler's rule (box.max.y - max(0, box.min.y) > 1.4 / floorHeightAt tops <= 1.4), ranged behaviour for the ones that carry the only guns, and coin drops. Dragon should be a set-piece encounter, not a walking skinned mesh, until the rig pipeline proves it can hold one." 2 2>/dev/null
echo done
