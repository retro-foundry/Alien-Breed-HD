/* Requested corpse gibbing through ComputeBlast / Anims.s ExplodeIntoBits. */
#include "../src/objects.c"
#include "sb_decompress.h"
#include <assert.h>

GameState g_state;
static GameState state;
static LevelState geometry;
static GameObject objects[2], shots[NASTY_SHOT_SLOT_COUNT];
static uint8_t points[(NASTY_SHOT_SLOT_COUNT + 2) * 8];
static uint8_t previous_points[sizeof(points)];
static int noises, last_noise;
void audio_play_sample(int sample, int volume)
{
    (void)volume; noises++; last_noise = sample;
}
void audio_play_sfx(int sample, int volume, int emitter)
{
    (void)emitter;
    audio_play_sample(sample, volume);
}

static GameObject *setup(int type)
{
    memset(&state, 0, sizeof(state));
    memset(objects, 0, sizeof(objects));
    memset(shots, 0, sizeof(shots));
    memset(points, 0, sizeof(points));
    memset(previous_points, 0, sizeof(previous_points));
    memset(explosion_damage_flag, 0, sizeof(explosion_damage_flag));
    state.level = geometry;
    state.level.object_data = (uint8_t *)objects;
    state.level.object_points = points;
    state.level.prev_object_points = previous_points;
    state.level.num_object_points = NASTY_SHOT_SLOT_COUNT + 2;
    state.level.nasty_shot_data = (uint8_t *)shots;
    state.level.player_shot_data = NULL;
    state.level.plr1_obj = state.level.plr2_obj = NULL;
    state.plr1.zone = state.plr2.zone = -1;
    state.nasty = 1; state.temp_frames = 1;
    for (int i = 0; i < NASTY_SHOT_SLOT_COUNT; i++) {
        OBJ_SET_CID(&shots[i], i + 1); OBJ_SET_ZONE(&shots[i], -1);
    }
    GameObject *obj = &objects[0];
    OBJ_SET_CID(obj, 0); OBJ_SET_ZONE(obj, 1);
    OBJ_SET_CID(&objects[1], -1);
    obj->obj.number = type;
    obj->raw[6] = default_object_world_size[type].w;
    obj->raw[7] = default_object_world_size[type].h;
    int floor = obj_l(level_get_zone_data_ptr(&state.level, 1) + ZONE_OFF_FLOOR);
    obj_sw(obj->raw + 4, floor / 128 - 64);
    obj_sw(points, -736); obj_sw(points + 4, 328);
    memcpy(previous_points, points, sizeof(points));
    noises = 0; srand(1234);
    return obj;
}

static int gib_count(void)
{
    int count = 0;
    for (int i = 0; i < NASTY_SHOT_SLOT_COUNT; i++) {
        GameObject *bit = &shots[i];
        if (OBJ_ZONE(bit) < 0 || SHOT_SIZE(*bit) < 50 || SHOT_SIZE(*bit) > 53) continue;
        assert(SHOT_POWER(*bit) == 0 && SHOT_GRAV(*bit) == 40);
        assert(bit->obj.number == OBJ_NBR_BULLET);
        assert(obj_w(points + OBJ_CID(bit) * 8) == -736);
        assert(obj_w(points + OBJ_CID(bit) * 8 + 4) == 328);
        assert(!memcmp(points + OBJ_CID(bit) * 8, previous_points + OBJ_CID(bit) * 8, 8));
        count++;
    }
    return count;
}

static void blast(int damage, int distance)
{
    compute_blast(&state, -736 + distance, 328,
                  obj_w(objects[0].raw + 4) * 128, damage, 1, 0);
}

static void check_floater_report(void)
{
    GameObject *obj = setup(OBJ_NBR_FLYING_NASTY);
    NASTY_LIVES(*obj) = 0; OBJ_SET_DEADL(obj, 20);
    blast(100, 0);
    object_handle_flying_nasty(obj, &state);
    if (noises) fprintf(stderr, "Corpse explosion made %d sounds (last sample=%d)\n", noises, last_noise);
    assert(noises == 0);
    assert(OBJ_ZONE(obj) < 0 && gib_count() > 0);
    puts("PASS: exploding the resting floater corpse emits gibs without pain/death audio");
}

static void check_all_corpse_frames(void)
{
    const int types[] = {OBJ_NBR_ALIEN, OBJ_NBR_WORM, OBJ_NBR_MARINE,
        OBJ_NBR_TOUGH_MARINE, OBJ_NBR_FLAME_MARINE, OBJ_NBR_SMALL_RED_THING,
        OBJ_NBR_FLYING_NASTY};
    const int damages[] = {1, 100, 400};
    int cases = 0;
    for (unsigned t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        int type = types[t], index = obj_type_to_enemy_index(type);
        const EnemyParams *params = &enemy_params[index];
        int frames = 3;
        if (type != OBJ_NBR_FLYING_NASTY) {
            for (frames = 0; frames < 30 && params->death_frames[frames] >= 0; frames++) {}
            assert(frames > 0);
        }
        for (int frame = 0; frame < frames; frame++) {
            for (unsigned d = 0; d < sizeof(damages) / sizeof(damages[0]); d++) {
                GameObject *obj = setup(type);
                if (type == OBJ_NBR_FLYING_NASTY) {
                    NASTY_LIVES(*obj) = 0; OBJ_SET_DEADL(obj, 18 + frame);
                } else {
                    enemy_apply_death_outcome(obj, params, false);
                    obj->obj.type_data[0] = frame;
                    OBJ_SET_DEADH(obj, params->death_frames[frame]);
                }
                /* Dormant and still-burning bodies must not need another AI tick. */
                obj->obj.worry = 0;
                state.enemy_burn_time_left[0] = 50;
                blast(damages[d], 0);
                assert(OBJ_ZONE(obj) < 0 && noises == 0);
                int count = gib_count();
                assert(count > 0);
                assert(state.enemy_burn_time_left[0] == 0 && explosion_damage_flag[0] == 0);
                blast(damages[d], 0);
                assert(gib_count() == count && noises == 0);
                cases++;
            }
        }
    }
    printf("PASS: %d corpse-frame/blast-strength cases: seven retained corpse types, falling/settled floaters, dormant/burning bodies, no repeat gibbing\n", cases);
}

static void check_boundaries(void)
{
    GameObject *obj = setup(OBJ_NBR_ALIEN);
    enemy_apply_death_outcome(obj, &enemy_params[0], false);
    GameObject before = *obj;
    blast(0, 0); blast(100, 1000);
    assert(!memcmp(&before, obj, sizeof(before)) && gib_count() == 0 && noises == 0);

    /* Negative object numbers also identify decorative props. */
    for (int vector = 0; vector < 2; vector++) {
        obj = setup(OBJ_NBR_ALIEN);
        enemy_apply_death_outcome(obj, &enemy_params[0], false);
        if (vector) obj->raw[6] = OBJ_3D_SPRITE;
        else OBJ_SET_DEADH(obj, 0); /* Authored billboard, not a death frame. */
        before = *obj;
        blast(100, 0);
        assert(!memcmp(&before, obj, sizeof(before)) && gib_count() == 0 && noises == 0);
    }
    obj = setup(OBJ_NBR_KEY); obj->obj.can_see = 8;
    before = *obj; blast(400, 0);
    assert(!memcmp(&before, obj, sizeof(before)) && gib_count() == 0);

    /* Living enemies keep their normal damage and pain response. */
    obj = setup(OBJ_NBR_FLYING_NASTY); NASTY_LIVES(*obj) = 50;
    blast(1, 0);
    assert(NASTY_LIVES(*obj) == 50 && gib_count() == 0);
    assert(!enemy_check_damage(obj, &enemy_params[9], &state));
    assert(NASTY_LIVES(*obj) == 49 && noises == 1 && last_noise == 8);

    obj = setup(OBJ_NBR_FLYING_NASTY); NASTY_LIVES(*obj) = 0; OBJ_SET_DEADL(obj, 20);
    obj->raw[19] = 100;
    object_handle_flying_nasty(obj, &state);
    assert(noises == 0 && OBJ_ZONE(obj) == 1 && gib_count() == 0);
    obj->raw[19] = 100; explosion_damage_flag[0] = 1;
    object_handle_flying_nasty(obj, &state);
    assert(noises == 0 && OBJ_ZONE(obj) < 0 && gib_count() > 0);

    obj = setup(OBJ_NBR_FLYING_NASTY); NASTY_LIVES(*obj) = 0; OBJ_SET_DEADL(obj, 20);
    for (int i = 0; i < NASTY_SHOT_SLOT_COUNT; i++) OBJ_SET_ZONE(&shots[i], 1);
    blast(400, 0);
    assert(noises == 0 && OBJ_ZONE(obj) < 0 && gib_count() == 0);
    puts("PASS: range/zero blast, decorative props, blue key, living pain, stale corpse damage and full debris pool");
}

static void check_explosive_weapons(void)
{
    const int types[] = {OBJ_NBR_ALIEN, OBJ_NBR_FLYING_NASTY};
    const int guns[] = {AB3D_GUN_ROCKET, AB3D_GUN_GRENADE_LAUNCHER};
    for (int type = 0; type < 2; type++) {
        for (int gun = 0; gun < 2; gun++) {
            GameObject *corpse = setup(types[type]);
            if (types[type] == OBJ_NBR_FLYING_NASTY) {
                NASTY_LIVES(*corpse) = 0; OBJ_SET_DEADL(corpse, 20);
            } else {
                enemy_apply_death_outcome(corpse, &enemy_params[0], false);
            }
            GameObject projectile = {0};
            int cid = NASTY_SHOT_SLOT_COUNT + 1;
            OBJ_SET_CID(&projectile, cid); OBJ_SET_ZONE(&projectile, 1);
            projectile.obj.number = OBJ_NBR_BULLET;
            SHOT_SIZE(projectile) = guns[gun];
            const GunDataEntry *data = &default_plr1_guns[guns[gun]];
            SHOT_SET_FLAGS(projectile, data->shot_flags);
            SHOT_SET_GRAV(projectile, data->shot_gravity);
            SHOT_POWER(projectile) = data->shot_power;
            int y = obj_w(corpse->raw + 4) * 128;
            if (guns[gun] == AB3D_GUN_ROCKET) {
                /* Rockets have no fuse: detonate against the real room floor. */
                y = obj_l(level_get_zone_data_ptr(&state.level, 1) + ZONE_OFF_FLOOR) - 5 * 128;
            } else {
                SHOT_SET_LIFE(projectile, data->bullet_lifetime + 1);
            }
            SHOT_SET_ACCYPOS(projectile, y);
            obj_sw(projectile.raw + 4, y / 128);
            obj_sw(points + cid * 8, -736); obj_sw(points + cid * 8 + 4, 328);
            object_handle_bullet(&projectile, &state);
            assert(OBJ_ZONE(corpse) < 0 && gib_count() > 0);
            assert(!memcmp(points+cid*8,previous_points+cid*8,8)); /* Pop must not interpolate from the flight path. */
            assert(noises == 1 && last_noise == 15); /* Weapon explosion only. */
        }
    }
    GameObject *corpse = setup(OBJ_NBR_FLYING_NASTY);
    NASTY_LIVES(*corpse) = 0; OBJ_SET_DEADL(corpse, 20);
    GameObject barrel = {0};
    int cid = NASTY_SHOT_SLOT_COUNT + 1;
    OBJ_SET_CID(&barrel, cid); OBJ_SET_ZONE(&barrel, 1);
    barrel.obj.number = OBJ_NBR_BARREL;
    NASTY_LIVES(barrel) = 1; NASTY_DAMAGE(barrel) = 1;
    obj_sw(points + cid * 8, -736); obj_sw(points + cid * 8 + 4, 328);
    object_handle_barrel(&barrel, &state);
    assert(OBJ_ZONE(corpse) < 0 && gib_count() > 0);
    assert(noises == 1 && last_noise == 15);
    puts("PASS: actual rocket floor impact, grenade fuse and barrel detonation gib corpses; only the weapon explosion sound plays");
}

/* Independent .dyinganim lookup in the original countdown direction:
 * NormalAlien.s: 11*33,15*32; HalfWorm.s: 6*20,10*19,10*18;
 * MutantMarine.s / ToughMarine.s / FlameMarine.s: 6*18,10*17,10*16.
 * Each handler subtracts TempFrames from ThirdTimer, initially 25. */
static int source_dying_frame(int type, int remaining)
{
    if (type == OBJ_NBR_ALIEN) return remaining < 11 ? 33 : 32;
    if (type == OBJ_NBR_WORM) return remaining < 6 ? 20 : remaining < 16 ? 19 : 18;
    return remaining < 6 ? 18 : remaining < 16 ? 17 : 16;
}

static void check_death_animation_timing(void)
{
    const int types[] = {OBJ_NBR_ALIEN, OBJ_NBR_WORM, OBJ_NBR_MARINE,
                         OBJ_NBR_TOUGH_MARINE, OBJ_NBR_FLAME_MARINE};
    /* 50, 25, 16.7, 10 and 3.3 updates/s, plus uneven/zero-tick updates. */
    const int16_t cadence[][6] = {{1,1,1,1,1,1}, {2,2,2,2,2,2},
        {3,3,3,3,3,3}, {5,5,5,5,5,5}, {15,15,15,15,15,15}, {0,1,0,3,15,2}};
    int checks = 0;
    for (unsigned t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        for (unsigned c = 0; c < sizeof(cadence) / sizeof(cadence[0]); c++) {
            int type = types[t], elapsed = 0;
            GameObject *obj = setup(type);
            enemy_apply_death_outcome(obj, &enemy_params[obj_type_to_enemy_index(type)], false);
            for (int step = 0; step < 40; step++) {
                state.temp_frames = cadence[c][step % 6];
                elapsed += state.temp_frames;
                int remaining = elapsed < 25 ? 25 - elapsed : 0;
                objects_update(&state);
                if (OBJ_DEADH(obj) != source_dying_frame(type, remaining)) {
                    fprintf(stderr, "Death timing type=%d cadence=%u elapsed=%d: frame=%d expected=%d\n",
                            type, c, elapsed, OBJ_DEADH(obj), source_dying_frame(type, remaining));
                    abort();
                }
                assert(obj->obj.type_data[1] == type);
                assert(obj->obj.number == OBJ_NBR_DEAD && OBJ_ZONE(obj) == 1);
                assert(dead_object_is_runtime_corpse(obj));
                assert(OBJ_DEADL(obj) == 0 && noises == 0 && gib_count() == 0);
                checks++;
            }
        }
    }
    printf("PASS: %d death countdown checkpoints match original tables at equal elapsed time across six update cadences\n", checks);

    /* BigRedThing.s / BigClaws.s add #1 to 10(a0) once per call, even when
     * TempFrames > 1. Keep their separate source cadence and resting frame. */
    const int per_call_types[] = {OBJ_NBR_HUGE_RED_THING, OBJ_NBR_SMALL_RED_THING};
    for (unsigned t = 0; t < sizeof(per_call_types) / sizeof(per_call_types[0]); t++) {
        GameObject *obj = setup(per_call_types[t]);
        enemy_apply_death_outcome(obj, &enemy_params[obj_type_to_enemy_index(per_call_types[t])], false);
        for (int step = 1; step <= 40; step++) {
            state.temp_frames = 15;
            objects_update(&state);
            assert(OBJ_DEADH(obj) == (step < 9 ? step : 9));
            assert(obj->obj.number == OBJ_NBR_DEAD && OBJ_ZONE(obj) == 1);
        }
    }

    for (int vector = 0; vector < 2; vector++) {
        GameObject *obj = setup(OBJ_NBR_MARINE);
        enemy_apply_death_outcome(obj, &enemy_params[6], false);
        if (vector) obj->raw[6] = OBJ_3D_SPRITE;
        else OBJ_SET_DEADH(obj, 0); /* An authored billboard, not a corpse. */
        GameObject before = *obj;
        state.temp_frames = 15;
        objects_update(&state);
        assert(!memcmp(obj->raw + 8, before.raw + 8, 4));
        assert(!memcmp(obj->obj.type_data, before.obj.type_data, 2));
    }
    puts("PASS: per-call red-enemy death cadence, persistent corpses and authored prop frames retained");
}

/* Anims.s RockPop is shared by rockets, grenades and the twelve
 * ComputeBlast flame particles. Its sizes increase from 100 to 230 and
 * the original frame/height sequence is independent of the display FPS. */
static void check_explosion_cadence(void)
{
    const uint8_t frames[]={0,1,2,3,4,4,5,5,6,6,7,7,8,8};
    const int cadences[]={1,2,3,4,5,7};
    const int guns[]={AB3D_GUN_ROCKET,AB3D_GUN_GRENADE_LAUNCHER};
    unsigned checks=0;
    for(unsigned gun=0;gun<2;++gun)for(int first=0;first<=3;++first)
        for(unsigned c=0;c<sizeof cadences/sizeof cadences[0];++c) {
            GameObject pop={0};
            int y=1024*128,expected_y=y;
            OBJ_SET_ZONE(&pop,1);
            SHOT_SIZE(pop)=guns[gun];
            SHOT_STATUS(pop)=1;
            SHOT_ANIM(pop)=first;
            SHOT_SET_ANIM_ACCUM(pop,SHOT_POP_FIRST_FRAME_PENDING);
            SHOT_SET_ACCYPOS(pop,y);
            state.temp_frames=cadences[c];
            object_handle_bullet(&pop,&state);
            int emitted=first;
            if(first!=1)expected_y-=4*128;
            for(int elapsed=0;;) {
                assert(OBJ_ZONE(&pop)==1 && SHOT_STATUS(pop));
                assert(pop.raw[6]==100+10*emitted && pop.raw[7]==pop.raw[6]);
                assert(obj_w(pop.raw+8)==8 && obj_w(pop.raw+10)==frames[emitted]);
                assert(pop.raw[14]==32 && pop.raw[15]==32);
                assert(SHOT_ACCYPOS(pop)==expected_y && obj_w(pop.raw+4)==expected_y/128);
                assert(SHOT_ANIM(pop)==emitted+1);
                ++checks;
                elapsed+=cadences[c];
                int target=first+elapsed/2;
                object_handle_bullet(&pop,&state);
                if(target>=14) {
                    assert(OBJ_ZONE(&pop)<0 && !SHOT_STATUS(pop));
                    break;
                }
                while(emitted<target) {
                    ++emitted;
                    if(emitted!=1)expected_y-=4*128;
                }
            }
        }
    for(unsigned c=0;c<sizeof cadences/sizeof cadences[0];++c) {
        GameObject barrel={0};
        OBJ_SET_ZONE(&barrel,1);
        barrel.obj.number=OBJ_NBR_BARREL;
        obj_sw(barrel.raw+8,8);
        obj_sw(barrel.raw+6,0x2020);
        state.temp_frames=cadences[c];
        for(int elapsed=state.temp_frames;;elapsed+=state.temp_frames) {
            object_handle_barrel(&barrel,&state);
            int frame=elapsed/2;
            if(frame>=8) {assert(OBJ_ZONE(&barrel)<0);break;}
            assert(obj_w(barrel.raw+10)==frame);
            assert((uint16_t)obj_w(barrel.raw+6)==0x2020+frame*0x404);
            ++checks;
        }
    }
    printf("PASS: %u explosion entries match RockPop/ItsABarrel at six logic cadences\n",checks);
}

/* Anims.s Flash: add the capped change to the source room, every
 * ToListOfGraph record and both sides of each ToZonePts vertex. */
static void check_blast_lighting(void)
{
    LevelState level=geometry;
    int zones=level_zone_slot_count(&level);
    int points=level_point_count(&level);
    assert(zones<=BLAST_LIGHT_ZONES && points<=BLAST_LIGHT_POINTS);
    int16_t zone_base[BLAST_LIGHT_ZONES][2],point_base[BLAST_LIGHT_POINTS][2];
    int zone_hits[BLAST_LIGHT_ZONES]={0},point_hits[BLAST_LIGHT_POINTS]={0};
    int source=1;
    const uint8_t *room=level_get_zone_data_ptr(&level,source);
    assert(room);
    ++zone_hits[source];
    for(const uint8_t *p=room+ZONE_OFF_LIST_OF_GRAPH;obj_w(p)>=0;p+=8) {
        int z=obj_w(p);
        assert(z<zones);
        ++zone_hits[z];
    }
    for(const uint8_t *p=room+obj_w(room+ZONE_OFF_PTS);obj_w(p)>=0;p+=2) {
        int point=obj_w(p);
        assert(point<points);
        ++point_hits[point];
    }
    for(int z=0;z<zones;++z)for(int upper=0;upper<2;++upper)
        zone_base[z][upper]=level_get_zone_brightness(&level,z,upper);
    for(int p=0;p<points;++p)for(int upper=0;upper<2;++upper)
        point_base[p][upper]=level_get_point_brightness(&level,p,upper);

    level_blast_light_flash(&level,source,64);
    for(int phase=0;phase<4;++phase) {
        /* Repeated render lookups leave the simulation clock untouched.
         * A second blast one VBlank later expires independently. */
        int change=phase==0?-20:phase==1?-27:phase==2?-7:0;
        for(int z=0;z<zones;++z)for(int upper=0;upper<2;++upper)
            assert(level_get_zone_brightness(&level,z,upper)==zone_base[z][upper]+change*zone_hits[z]);
        for(int p=0;p<points;++p)for(int upper=0;upper<2;++upper)
            assert(level_get_point_brightness(&level,p,upper)==point_base[p][upper]+change*point_hits[p]);
        level_blast_light_advance(&level,1);
        if(phase==0)level_blast_light_flash(&level,source,7);
    }
    level_blast_light_flash(&level,source,40);
    level_blast_light_advance(&level,3);
    assert(!level_blast_light_active(&level));
    puts("PASS: Flash source room, graph rooms, shared vertices, both halves, overlapping flashes and VBlank expiry");
}

int main(void)
{
    math_tables_init(); size_t bytes;
    assert(!sb_load_file("amiga/data/levels/level_h/twolev.bin", &geometry.data, &bytes));
    geometry.data_byte_count = bytes;
    assert(!sb_load_file("amiga/data/levels/level_h/twolev.graph.bin", &geometry.graphics, &bytes));
    geometry.graphics_byte_count = bytes;
    assert(!level_parse(&geometry));
    check_floater_report();
    check_all_corpse_frames();
    check_boundaries();
    check_explosive_weapons();
    check_death_animation_timing();
    check_blast_lighting();
    check_explosion_cadence();
    return 0;
}
