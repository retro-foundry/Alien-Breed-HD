/* Render real door records: the texture is fixed to the moving panel, so a
 * material point above its lower edge must retain its texel while it moves. */
#include "../src/renderer.c"
#include "objects.h"
#include "sb_decompress.h"
#include <assert.h>

GameState g_state;
void audio_play_sample(int sample, int volume) { (void)sample; (void)volume; }

enum { TEST_W = 4, TEST_H = 2048, TEST_CENTRE = TEST_H / 2 };
static uint8_t tags[TEST_W * TEST_H], palette[4096], texture[64*512];
static RendererPixel pixels[TEST_W * TEST_H];
static uint16_t rendered[2][TEST_H];
static RenderSliceContext slice;

typedef struct {
    int controllers, faces, shifted, samples;
} LiftChecks;

static void check_lift_encodings(void)
{
    /* The same longword can describe legacy tile 16 or packed tile 1.
     * Exercise both representations, vertical offsets, and an existing
     * packed controller whose phase differs from its graphic record. */
    static const struct {
        uint32_t base;
        int16_t authored_tile, authored_row, tile, row;
    } cases[] = {
        {0x00002009, 2, 9, 2, 9},
        {0x00020009, 2, 9, 2, 9},
        {0x0002fff9, 2, -7, 2, -7},
        {0x00010000, 16, 0, 16, 0},
        {0x00010000, 1, 0, 1, 0},
        {0x00030015, 0, 0, 3, 21},
        {0x00000009, 0, 9, 0, 9},
        {0x00000000, 3, -7, 3, -7},
        {0x00002000, 4, 17, 4, 17},
        {0x00002000, 4, 0, 4, 0},
        {0xfffff000, -1, 0, -1, 0},
        {0x00032000, 0, 0, 3, 8192},
        {0x00020009, 3, 17, 3, 17},
        {0x00020009, 0, 17, 2, 17},
        {0x00020009, 3, 0, 3, 9},
    };
    uint8_t wall[30]={0}, lift[20]={0}, entry[10]={0};
    uint32_t offsets[]={0,1};
    int16_t heights[]={64};
    LevelState level={.graphics=wall,.graphics_byte_count=sizeof wall,
        .lift_data=lift,.num_lifts=1,.lift_wall_list=entry,
        .lift_wall_list_offsets=offsets,.lift_wall_texture_heights=heights};
    for (unsigned i=0;i<sizeof cases/sizeof *cases;i++) {
        obj_sw(wall+10,cases[i].authored_tile);
        obj_sw(wall+12,cases[i].authored_row);
        obj_sl(entry+6,(int32_t)cases[i].base);
        int16_t row=0,fromtile=0,height=0;
        assert(renderer_lift_wall_texture_info_for_gfx_off(&level,0,obj_w(wall+10),obj_w(wall+12),&row,&fromtile,&height));
        assert(fromtile==cases[i].tile*16 && row==cases[i].row && height==64);
    }
    puts("PASS: legacy and packed lift alignment, signed row offsets and ambiguous tile bases");
}

static void check_level_lifts(GameState *state,LiftChecks *checks)
{
    LevelState *level=&state->level;
    if (!level->num_lifts) return;
    unsigned count=level->lift_wall_list_offsets[level->num_lifts];
    uint32_t *authored=calloc(count,sizeof *authored);
    assert(authored || !count);
    for (unsigned j=0;j<count;j++) {
        uint32_t off=(uint32_t)obj_l(level->lift_wall_list+j*10+2);
        authored[j]=(uint32_t)obj_l(level->graphics+off+10);
        if (authored[j]>>16) checks->shifted++;
    }
    for (int step=0;step<4;step++) {
        for (int li=0;li<level->num_lifts;li++) {
            uint8_t *lift=level->lift_data+li*20;
            int32_t top=obj_l(lift+10),bottom=obj_l(lift+14);
            if (step) obj_sl(lift+4,bottom+(int32_t)(((int64_t)top-bottom)*(step-1)/2));
        }
        objects_apply_moving_positions(state);
        for (int li=0;li<level->num_lifts;li++) {
            for (unsigned j=level->lift_wall_list_offsets[li];j<level->lift_wall_list_offsets[li+1];j++) {
                uint32_t off=(uint32_t)obj_l(level->lift_wall_list+j*10+2);
                const uint8_t *wall=level->graphics+off;
                int16_t row=0,fromtile=0,height=0;
                assert(renderer_lift_wall_texture_info_for_gfx_off(level,off,obj_w(wall+10),obj_w(wall+12),&row,&fromtile,&height));
                int16_t expected_tile=(int16_t)(authored[j]>>16);
                int16_t expected_row=(int16_t)authored[j];
                assert((uint32_t)obj_l(wall+10)==authored[j]);
                assert(fromtile==expected_tile*16 && (row&wall[16])==(expected_row&wall[16]));
                assert(obj_l(wall+20)==obj_l(level->lift_data+li*20+4));
                assert(height==level->lift_wall_texture_heights[j]);
                checks->samples++;
            }
        }
    }
    checks->controllers+=level->num_lifts;
    checks->faces+=count;
    free(authored);
}

static void raster_animated_wall(const uint8_t *wall,int32_t camera_y,
                                 int32_t span,int32_t phase,int16_t fromtile)
{
    int16_t top = (int16_t)((obj_l(wall + 20) - camera_y) >> 8);
    int16_t bot = (int16_t)((obj_l(wall + 24) - camera_y) >> 8);
    for (int pack = 0; pack < 2; pack++) {
        memset(pixels, 0, sizeof(pixels));
        render_slice_context_init(&slice, 0, 0, 0, TEST_H - 1);
        slice.cur_wall_pal = palette;
        slice.update_column_clip = 0;
        draw_wall_rasterize_segment(&slice, 0, 0, 0, 1,
            (1LL << 24) / RENDER_SCALE, 0, 0, 0, 0, 0,
            top, bot, texture, wall[16], wall[17], 0,
            phase, fromtile+pack, obj_w(wall + 14), span, 64);
        for (int y = 0; y < TEST_H; y++) {
            uint16_t colour = renderer_pixel_to_c12(pixels[renderer_cw_index_xy(0, y, TEST_W, TEST_H)]);
            rendered[pack][y] = colour ? colour - 1 : UINT16_MAX;
        }
    }
}

static void raster_door(const LevelState *level,uint32_t offset,int32_t camera_y)
{
    const uint8_t *wall=level->graphics+offset;
    int32_t span=0,phase=0;
    assert(renderer_door_wall_texture_info_for_gfx_off(level,offset,wall[17],&span,&phase,NULL));
    raster_animated_wall(wall,camera_y,span,phase,0);
}

/* Independent row oracle: two adjacent columns encode the row's low and
 * high bits in their respective packed lanes. Populate the expected tile
 * only, so incorrect horizontal alignment also fails the pixel comparison. */
static void prepare_shifted_texture(int rows,int16_t fromtile)
{
    memset(texture,0,sizeof texture);
    for(int pack=0;pack<2;++pack) {
        unsigned column=fromtile+pack;
        for(int row=0;row<rows;++row) {
            size_t off=((column/3)*(unsigned)rows+row)*2u;
            assert(off+2<=sizeof texture);
            uint16_t value=(uint16_t)obj_w(texture+off);
            value|=(uint16_t)(((row>>(pack*5))&31)<<((column%3)*5));
            obj_sw(texture+off,(int16_t)value);
        }
    }
}

static void load_level_source(GameState *state,int map)
{
    memset(state,0,sizeof *state);
    state->plr1.zone=state->plr2.zone=-1;state->temp_frames=1;
    char path[128];size_t bytes;
    snprintf(path,sizeof path,"amiga/data/levels/level_%c/twolev.bin",'a'+map);
    assert(!sb_load_file(path,&state->level.data,&bytes));state->level.data_byte_count=bytes;
    snprintf(path,sizeof path,"amiga/data/levels/level_%c/twolev.graph.bin",'a'+map);
    assert(!sb_load_file(path,&state->level.graphics,&bytes));state->level.graphics_byte_count=bytes;
}

static void check_authored_wall_shifts(void)
{
    static GameState state;
    load_level_source(&state,0);
    LevelState *level=&state.level;
    /* Level A fixtures include a closed door above world Y=0, a previously
     * shifted door, a zero-offset controller, and an explicitly encoded HD
     * phase. Edit the initial graph words before parsing, as a level editor
     * would, while retaining the original controller bytes where possible. */
    static const struct {
        uint32_t graphic,raw_base,aligned_base;
        int16_t tile,row;
    } doors[]={
        {4572,0,0x2009,2,57},              /* native scroll 48, added 9 rows */
        {7010,0x1000,0x30f9,3,41},        /* stale tile and negative row shift */
        {4830,0,0x0009,0,57},             /* vertical-only wall edit */
        {7388,0x1000,0x3000,3,48},        /* horizontal-only wall edit */
        {1704,0x400b,0x400b,0,0},         /* explicit controller-only alignment */
        {2090,0x10f9,0x10f9,1,-7},        /* synchronized editor alignment */
    };
    static const struct {
        uint32_t graphic,raw_base;
        int16_t tile,row;
    } lifts[]={
        {6548,0,2,-9},
        {5746,0x2000,4,17},
        {6094,0x2000,4,0},
        {20438,0x8000,8,-5},
    };
    uint8_t *graphics=level->graphics;
    assert(obj_l(graphics+22386+2)==1704 && obj_l(graphics+22396+2)==2090);
    obj_sl(graphics+22386+6,0x400b);
    obj_sl(graphics+22396+6,0x10f9);
    for(unsigned i=0;i<sizeof doors/sizeof *doors;++i) {
        obj_sw(graphics+doors[i].graphic+10,doors[i].tile);
        obj_sw(graphics+doors[i].graphic+12,doors[i].row);
    }
    for(unsigned i=0;i<sizeof lifts/sizeof *lifts;++i) {
        obj_sw(graphics+lifts[i].graphic+10,lifts[i].tile);
        obj_sw(graphics+lifts[i].graphic+12,lifts[i].row);
    }
    /* A compiled HD lift can specify its initial floor explicitly. The
     * other face retains the original game's deferred initial geometry. */
    obj_sl(graphics+lifts[0].graphic+20,-144*256);
    assert(!level_parse(level) && level->door_wall_textures);
    int door_ids[sizeof doors/sizeof *doors],lift_ids[sizeof lifts/sizeof *lifts];
    uint32_t door_entries[sizeof doors/sizeof *doors],lift_entries[sizeof lifts/sizeof *lifts];
    for(unsigned i=0;i<sizeof doors/sizeof *doors;++i) {
        door_ids[i]=renderer_find_dynamic_wall(level->door_wall_list,level->door_wall_list_offsets,
            level->num_doors,level->door_wall_textures,doors[i].graphic,&door_entries[i]);
        assert(door_ids[i]>=0);
        assert((uint32_t)obj_l(level->door_wall_list+door_entries[i]*10+6)==doors[i].raw_base);
        assert(level_door_wall_texture_base(level,door_entries[i])==doors[i].aligned_base);
        int32_t span,phase;int16_t tile;
        assert(renderer_door_wall_texture_info_for_gfx_off(level,doors[i].graphic,
            graphics[doors[i].graphic+17],&span,&phase,&tile));
        assert(tile==(int16_t)(doors[i].aligned_base>>12)*16);
    }
    for(unsigned i=0;i<sizeof lifts/sizeof *lifts;++i) {
        lift_ids[i]=renderer_find_dynamic_wall(level->lift_wall_list,level->lift_wall_list_offsets,
            level->num_lifts,NULL,lifts[i].graphic,&lift_entries[i]);
        assert(lift_ids[i]>=0);
        assert((uint32_t)obj_l(level->lift_wall_list+lift_entries[i]*10+6)==lifts[i].raw_base);
    }
    uint8_t *saved_entry=level->door_wall_list+door_entries[0]*10;
    obj_sl(saved_entry+6,0x500a);
    assert(level_door_wall_texture_base(level,door_entries[0])==0x500a);
    obj_sl(saved_entry+6,(int32_t)doors[0].raw_base);
    /* Reproduce the live graphics words in a save made before the fix.
     * The parsed source base must survive restoring those overwritten words. */
    for(unsigned i=0;i<4;++i) {
        unsigned scroll=(uint32_t)(-(obj_l(level->door_data+door_ids[i]*22+4)>>8))&255u;
        uint32_t old=((doors[i].raw_base>>12)<<16)|((doors[i].raw_base&4095u)+scroll);
        obj_sl(graphics+doors[i].graphic+10,(int32_t)old);
    }
    int checked=0;
    for(int step=0;step<=8;++step) {
        int progress=step<=4?step:8-step;
        for(unsigned i=0;i<sizeof doors/sizeof *doors;++i) {
            uint8_t *door=level->door_data+door_ids[i]*22;
            int32_t closed=obj_l(door+14),open=obj_l(door+10);
            obj_sl(door+4,closed+(int32_t)(((int64_t)open-closed)*progress/4));obj_sw(door+8,0);
        }
        for(unsigned i=0;i<sizeof lifts/sizeof *lifts;++i) {
            uint8_t *lift=level->lift_data+lift_ids[i]*20;
            int32_t bottom=obj_l(lift+14),top=obj_l(lift+10);
            obj_sl(lift+4,bottom+(int32_t)(((int64_t)top-bottom)*progress/4));obj_sw(lift+8,0);
        }
        if(!step)objects_apply_moving_positions(&state);
        else {door_routine(&state);lift_routine(&state);}
        for(unsigned i=0;i<sizeof doors/sizeof *doors;++i) {
            uint8_t *wall=graphics+doors[i].graphic,*door=level->door_data+door_ids[i]*22;
            uint32_t base=doors[i].aligned_base;
            unsigned scroll=(uint32_t)(-(obj_l(door+4)>>8))&255u;
            assert((uint32_t)obj_l(wall+10)==(((base>>12)<<16)|((base&4095u)+scroll)));
            assert((uint32_t)obj_l(level->door_wall_list+door_entries[i]*10+6)==doors[i].raw_base);
            int32_t span,phase;int16_t tile;
            assert(renderer_door_wall_texture_info_for_gfx_off(level,doors[i].graphic,wall[17],&span,&phase,&tile));
            assert(tile==(int16_t)(base>>12)*16);
            int32_t top=obj_l(wall+20),bottom=obj_l(wall+24),closed=obj_l(door+14);
            if(bottom-top<4*256)continue;
            int32_t height=level->door_wall_textures[door_entries[i]].height*256;
            int rows=1<<wall[17];int32_t camera=top+(closed-top)/2;
            prepare_shifted_texture(rows,(int16_t)(base>>12)*16);
            raster_animated_wall(wall,camera,span,phase,tile);
            int screen_top=((top-camera)>>8)+TEST_CENTRE,screen_bottom=((bottom-camera)>>8)+TEST_CENTRE;
            for(int fraction=1;fraction<=3;++fraction) {
                int y=screen_top+(screen_bottom-screen_top)*fraction/4;
                int64_t point=(int64_t)(y-TEST_CENTRE)*256+camera;
                int expected=((base&4095u)+(point-bottom+height)*rows/height)&wall[16];
                int actual=rendered[0][y]|(rendered[1][y]<<5);
                int error=(actual-expected)&wall[16];
                assert(rendered[0][y]!=UINT16_MAX && rendered[1][y]!=UINT16_MAX && (error<=1 || error>=wall[16]));
                checked++;
            }
        }
        for(unsigned i=0;i<sizeof lifts/sizeof *lifts;++i) {
            uint8_t *wall=graphics+lifts[i].graphic;
            int16_t row,tile,height;
            assert(renderer_lift_wall_texture_info_for_gfx_off(level,lifts[i].graphic,obj_w(wall+10),obj_w(wall+12),&row,&tile,&height));
            assert(row==lifts[i].row && tile==lifts[i].tile*16);
            assert(obj_w(wall+10)==lifts[i].tile && obj_w(wall+12)==lifts[i].row);
            assert((uint32_t)obj_l(level->lift_wall_list+lift_entries[i]*10+6)==lifts[i].raw_base);
            int32_t top=obj_l(wall+20),bottom=obj_l(wall+24);
            if(bottom-top<4*256)continue;
            int live=(bottom-top)>>8,rows=1<<wall[17];int32_t camera=top+(bottom-top)/2;
            int32_t span=(height>0?renderer_scaled_dynamic_wall_texture_height(live,height,wall[17]):live)*65536;
            prepare_shifted_texture(rows,lifts[i].tile*16);
            raster_animated_wall(wall,camera,span,(int32_t)((uint32_t)(uint16_t)row<<16),tile);
            int screen_top=((top-camera)>>8)+TEST_CENTRE,screen_bottom=((bottom-camera)>>8)+TEST_CENTRE;
            for(int fraction=1;fraction<=3;++fraction) {
                int y=screen_top+(screen_bottom-screen_top)*fraction/4;
                int64_t point=(int64_t)(y-TEST_CENTRE)*256+camera;
                int expected=(lifts[i].row+(height>0?(point-top)*rows/(height*256):(point-top)/256))&wall[16];
                int actual=rendered[0][y]|(rendered[1][y]<<5);
                int error=(actual-expected)&wall[16];
                assert(rendered[0][y]!=UINT16_MAX && rendered[1][y]!=UINT16_MAX && (error<=1 || error>=wall[16]));
                checked++;
            }
        }
    }
    assert(checked>0);
    printf("PASS: %d custom aligned door/lift pixel samples, stale controller bases and old saved graphics\n",checked);
}

static int check_level(int map, int *doors, int *faces, LiftChecks *lifts)
{
    static GameState state;
    load_level_source(&state,map);
    assert(!level_parse(&state.level));
    LevelState *level = &state.level;
    for(uint32_t j=0;level->num_doors && j<level->door_wall_list_offsets[level->num_doors];++j)
        assert(level->door_wall_textures[j].source_base==level->door_wall_textures[j].aligned_base);
    int samples = 0;
    for (int step = 0; step <= 32; step++) {
        int progress = step <= 16 ? step : 32 - step;
        for (int di = 0; di < level->num_doors; di++) {
            uint8_t *door = level->door_data + di * 22;
            int32_t closed = obj_l(door + 14), open = obj_l(door + 10);
            obj_sl(door + 4, closed + (int32_t)(((int64_t)open - closed) * progress / 16));
            obj_sw(door + 8, 0);
        }
        door_routine(&state);
        for (int di = 0; di < level->num_doors; di++) {
            uint8_t *door = level->door_data + di * 22;
            for (unsigned j = level->door_wall_list_offsets[di]; j < level->door_wall_list_offsets[di + 1]; j++) {
                uint32_t offset = (uint32_t)obj_l(level->door_wall_list + j * 10 + 2);
                uint8_t *wall = level->graphics + offset;
                int32_t top = obj_l(wall + 20), bottom = obj_l(wall + 24);
                if (bottom - top < 4 * 256) continue; /* Hidden/vanishing panel. */
                int32_t height = level->door_wall_textures[j].height * 256;
                int32_t closed = obj_l(door + 14);
                int32_t camera = top + (closed - top) / 2;
                int rows = 1 << wall[17]; assert(rows <= 256);
                for (int row = 0; row < rows; row++) {
                    uint16_t packed = (uint16_t)((row & 31) | (((row >> 5) & 31) << 5));
                    obj_sw(texture + row * 2, packed);
                }
                raster_door(level, offset, camera);
                int screen_top = ((top - camera) >> 8) + TEST_CENTRE;
                int screen_bottom = ((bottom - camera) >> 8) + TEST_CENTRE;
                for (int fraction = 1; fraction <= 3; fraction++) {
                    int y = screen_top + (screen_bottom - screen_top) * fraction / 4;
                    assert(y >= 0 && y < TEST_H);
                    assert(rendered[0][y] != UINT16_MAX && rendered[1][y] != UINT16_MAX);
                    int actual = rendered[0][y] | (rendered[1][y] << 5);
                    /* Independent physical reference: a full panel of authored
                     * height travels with its lower edge; only the exposed part
                     * is drawn. No absolute room-height phase belongs here. */
                    int64_t point_y = (int64_t)(y - TEST_CENTRE) * 256 + camera;
                    int64_t distance_from_panel_top = point_y - bottom + height;
                    int expected = (int)(distance_from_panel_top * rows / height) & wall[16];
                    int error = (actual - expected) & wall[16];
                    if (error > 1 && error < wall[16]) {
                        fprintf(stderr, "Rendered door slip: level=%d zone=%d gfx=%u step=%d y=%d actual-row=%d expected-row=%d\n",
                            map + 1, obj_w(door), offset, step, y, actual, expected);
                        return -1;
                    }
                    samples++;
                }
            }
        }
    }
    check_level_lifts(&state,lifts);
    *doors += level->num_doors;
    *faces += level->door_wall_list_offsets[level->num_doors];
    return samples;
}

int main(void)
{
    g_renderer.width = TEST_W; g_renderer.height = TEST_H;
    g_renderer.proj_y_scale = 1; g_renderer.view_center_y = TEST_CENTRE;
    g_renderer.buffer = tags; g_renderer.cw_buffer = pixels;
    for (unsigned i = 0; i < sizeof(palette) / 2; i++) obj_sw(palette + i * 2, (i % 32) + 1);
    int doors = 0, faces = 0, samples = 0;
    LiftChecks lifts={0};
    check_lift_encodings();
    check_authored_wall_shifts();
    for (int map = 0; map < 16; map++) {
        int result = check_level(map, &doors, &faces, &lifts);
        if (result < 0) return 1;
        samples += result;
    }
    assert(doors == 123 && faces == 245);
    assert(lifts.controllers==61 && lifts.faces==179 && lifts.shifted==7);
    printf("PASS: %d rendered texel samples, %d doors / %d faces across all 16 levels: closed alignment and opening/closing material motion\n", samples, doors, faces);
    printf("PASS: %d lift phase samples, %d lifts / %d faces across all 16 levels, %d nonzero authored tile offsets\n",
           lifts.samples,lifts.controllers,lifts.faces,lifts.shifted);
    return 0;
}
