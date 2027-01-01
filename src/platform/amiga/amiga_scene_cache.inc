/* Replay independent opaque terrain groups in the authored DoThisRoom / polyloop
 * order, between the live ObjDraw and water passes. All dynamic drawing and
 * the gameplay loop still execute on every frame. The stationary camera key,
 * exact stream bytes, animation inputs and incoming wall clips govern reuse. */
enum {
    SCENE_WIDTH=320, SCENE_HEIGHT=256, SCENE_GROUP_SLOTS=128,
    SCENE_GROUP_RECORDS=32, SCENE_GROUP_BYTES=1536,
    SCENE_CACHE_LIMIT=4*1024*1024, SCENE_MAX_RUNS=((SCENE_WIDTH+1)/2)*SCENE_HEIGHT,
    SCENE_CAPTURES_PER_FRAME=1
};
/* The world palettes expand 0RGB to RGB565. Component-order blue 1 is outside
 * that expansion. Equal bytes allow a fast scratch clear. */
#define SCENE_UNWRITTEN ((uint16_t)0x0101)

typedef struct {
    int16_t top[SCENE_WIDTH],bot[SCENE_WIDTH];
    int16_t top2[SCENE_WIDTH],bot2[SCENE_WIDTH];
    int32_t z[SCENE_WIDTH],z2[SCENE_WIDTH];
} AmigaSceneClip;

typedef struct {
    uint32_t offset;
    uint16_t count;
    uint16_t reserved;
} AmigaSceneRun;

typedef struct {
    const uint8_t *start;
    int32_t zone_floor,zone_roof;
    int16_t zone,upper,brightness;
    int16_t left,right,top,bot,wall_top,wall_bot,slice_left,slice_right;
    uint8_t update_clip,foreground;
    int16_t animation[3];
} AmigaSceneKey;

typedef struct {
    AmigaSceneKey key;
    unsigned generation;
    unsigned bytes,records,animation_mask;
    uint8_t stream[SCENE_GROUP_BYTES];
    int16_t foreground[SCENE_WIDTH];
    AmigaSceneClip before,after;
    AutomapStagedWall walls[SCENE_GROUP_RECORDS];
    unsigned wall_count,run_count,pixel_count,op_count;
    AmigaSceneClipOp *ops;
    unsigned op_capacity;
    bool ops_complete;
    void *storage;
    unsigned capacity;
    bool observed,ready,rejected;
} AmigaSceneGroup;

typedef struct {
    AmigaSceneGroup *entry;
    const uint8_t *end;
    RendererPixel *target;
    unsigned walls_before;
    bool verify;
} AmigaSceneCapture;

static AmigaSceneGroup amiga_scene_groups[SCENE_GROUP_SLOTS];
static RendererPixel *amiga_scene_scratch;
static AmigaSceneRun *amiga_scene_capture_runs;
static unsigned amiga_scene_frame_captures;
static Uint64 amiga_scene_capture_deadline;
static unsigned amiga_scene_generation=1,amiga_scene_bytes;
static unsigned amiga_scene_hits,amiga_scene_captures,amiga_scene_verified,amiga_scene_pixels;
static unsigned amiga_scene_key_misses,amiga_scene_clip_replays,amiga_scene_collisions;
static bool amiga_scene_active;

static void renderer_amiga_scene_reset(void)
{
    for(unsigned i=0;i<SCENE_GROUP_SLOTS;++i) {
        ab3d_aligned_free(amiga_scene_groups[i].storage);
        ab3d_aligned_free(amiga_scene_groups[i].ops);
    }
    memset(amiga_scene_groups,0,sizeof amiga_scene_groups);
    ab3d_aligned_free(amiga_scene_scratch);
    ab3d_aligned_free(amiga_scene_capture_runs);
    amiga_scene_scratch=NULL;amiga_scene_capture_runs=NULL;
    amiga_scene_bytes=0;
    amiga_scene_active=false;
    ++amiga_scene_generation;
    amiga_scene_hits=amiga_scene_captures=amiga_scene_verified=amiga_scene_pixels=0;
    amiga_scene_key_misses=amiga_scene_clip_replays=amiga_scene_collisions=0;
}

void renderer_amiga_invalidate_scene_cache(void)
{
    renderer_amiga_scene_reset();
    renderer_amiga_reset_billboard_rooms();
    memset(amiga_automap_commits,0,sizeof amiga_automap_commits);
    amiga_rotation_valid=false;
    amiga_lgr_source=amiga_lgr_level=NULL;
}

void renderer_amiga_scene_report(void)
{
    if(amiga_coarse_profile)
        printf("[" AMIGA_DISPLAY_NAME " WATER] spans=%u pixels=%u wide edge rows=%u\n",
            amiga_water_spans,amiga_water_pixels,amiga_water_wide_rows);
    if(amiga_coarse_profile)printf("[" AMIGA_DISPLAY_NAME " FLOOR] offscreen polygons rejected=%u\n",amiga_floor_poly_rejects);
    if(amiga_coarse_profile)
        printf("[" AMIGA_DISPLAY_NAME " WALL] fast columns=%u reference columns=%u projection rejects=%u texture rejects=%u narrow divisions=%u\n",
            amiga_wall_fast_columns,amiga_wall_reference_columns,amiga_wall_projection_reject,
            amiga_wall_texture_reject,amiga_wall_divisions);
    printf("[" AMIGA_DISPLAY_NAME "] Static terrain groups: hits=%u captured=%u verified=%u pixels=%u bytes=%u\n",
        amiga_scene_hits,amiga_scene_captures,amiga_scene_verified,amiga_scene_pixels,amiga_scene_bytes);
    if(amiga_verify_native_walls)printf("[" AMIGA_DISPLAY_NAME "] Native wall strips verified=%u\n",amiga_wall_verified);
    if(amiga_verify_native_water)printf("[" AMIGA_DISPLAY_NAME "] Native water pixels verified=%u\n",amiga_water_verified);
    if(amiga_verify_native_sprites)printf("[" AMIGA_DISPLAY_NAME "] Native sprite batches verified=%u\n",amiga_sprite_batches_verified);
    printf("[" AMIGA_DISPLAY_NAME "] Native geometry queries=%u verified=%u\n",amiga_geometry_fast_queries,amiga_geometry_verified);
    printf("[" AMIGA_DISPLAY_NAME "] Billboard room cache hits=%u misses=%u verified=%u\n",
        amiga_billboard_room_hits,amiga_billboard_room_misses,amiga_billboard_room_verified);
    if(amiga_verify_floor_math)printf("[" AMIGA_DISPLAY_NAME "] Native floor rows verified=%u\n",amiga_floor_math_verified);
    if(amiga_verify_floor_math)printf("[" AMIGA_DISPLAY_NAME "] Native floor edges verified=%u\n",amiga_floor_edges_verified);
    printf("[" AMIGA_DISPLAY_NAME "] Static group key misses=%u clip replays=%u collisions=%u\n",
        amiga_scene_key_misses,amiga_scene_clip_replays,amiga_scene_collisions);
}

static void renderer_amiga_scene_frame(void)
{
    const RendererState *r=&g_renderer;
    static int32_t y,center,scale,near_dist,max_dist,projection_width,height;
    if(!amiga_rotation_reused || r->yoff!=y || r->view_center_y!=center ||
       r->proj_y_scale!=scale || r->floor_uv_dist_near!=near_dist ||
       r->floor_uv_dist_max!=max_dist || g_proj_base_width!=projection_width || r->height!=height) {
        ++amiga_scene_generation;
        y=r->yoff;center=r->view_center_y;scale=r->proj_y_scale;
        near_dist=r->floor_uv_dist_near;max_dist=r->floor_uv_dist_max;
        projection_width=g_proj_base_width;height=r->height;
    }
    amiga_scene_active=amiga_static_scene_cache && amiga_rotation_reused &&
       r->width==SCENE_WIDTH && (r->height==240 || r->height==SCENE_HEIGHT) &&
       !g_renderer_profile_collect_stats && !g_debug_floor_gouraud_only &&
       !g_pick_capture_active && !g_renderer_rgb_raster_expand;
    amiga_scene_frame_captures=0;
    amiga_scene_active&=amiga_scene_scratch!=NULL;
    if(amiga_scene_active)
        amiga_scene_capture_deadline=SDL_GetPerformanceCounter()+SDL_GetPerformanceFrequency()/80;
}

void renderer_amiga_prepare_scene_cache(void)
{
    if(!amiga_static_scene_cache || amiga_scene_scratch ||
       g_renderer.width!=SCENE_WIDTH || (g_renderer.height!=240 && g_renderer.height!=SCENE_HEIGHT))return;
    amiga_scene_scratch=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,SCENE_WIDTH*SCENE_HEIGHT*sizeof(RendererPixel));
    amiga_scene_capture_runs=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,SCENE_MAX_RUNS*sizeof *amiga_scene_capture_runs);
    if(amiga_scene_scratch && amiga_scene_capture_runs)
        memset(amiga_scene_scratch,1,SCENE_WIDTH*SCENE_HEIGHT*sizeof(RendererPixel));
    else {
        ab3d_aligned_free(amiga_scene_scratch);ab3d_aligned_free(amiga_scene_capture_runs);
        amiga_scene_scratch=NULL;amiga_scene_capture_runs=NULL;
    }
}

/* The C library's byte-wise paths are costly for the small aligned spans
 * replayed by terrain groups. Compare and copy native words directly. */
static inline bool amiga_scene_memeq(const void *first,const void *second,unsigned bytes)
{
    const uint8_t *a=first,*b=second;
    if(((uintptr_t)a|(uintptr_t)b)&1)return memcmp(a,b,bytes)==0;
    unsigned longs=bytes/4;
    if(longs) {
        unsigned count=longs-1;
        uint8_t equal;
        __asm__ volatile("1: cmpm.l (%[a])+,(%[b])+\n\t"
            "dbne %[count],1b\n\tseq %[equal]"
            : [a] "+&a"(a),[b] "+&a"(b),[count] "+&d"(count),[equal] "=d"(equal)
            : : "cc","memory");
        if(!equal)return false;
    }
    if(bytes&2) {
        if(*(const uint16_t *)a!=*(const uint16_t *)b)return false;
        a+=2;b+=2;
    }
    return !(bytes&1) || *a==*b;
}

static inline void amiga_scene_copy_words(void *destination,const void *source,unsigned words)
{
    uint16_t *dst=destination;
    const uint16_t *src=source;
    unsigned groups=words/16;
    if(groups) {
        --groups;
        __asm__ volatile("1: move.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\t"
            "move.l (%[src])+,(%[dst])+\n\t"
            "dbra %[groups],1b"
            : [src] "+&a"(src),[dst] "+&a"(dst),[groups] "+&d"(groups): :"cc","memory");
    }
    unsigned pairs=(words&15)/2;
    if(pairs) {
        --pairs;
        __asm__ volatile("1: move.l (%[src])+,(%[dst])+\n\tdbra %[pairs],1b"
            : [src] "+&a"(src),[dst] "+&a"(dst),[pairs] "+&d"(pairs): :"cc","memory");
    }
    if(words&1)*dst=*src;
}

/* Only the clip strip can be changed by opaque walls. Preserve both depth
 * spans and their ordering, including the preexisting neighboring spans. */
static void amiga_scene_clip_read(AmigaSceneClip *snapshot,int left,int right)
{
    const ColumnClip *c=&g_renderer.clip;
    unsigned n=right-left;
#define READ_CLIP(field) amiga_scene_copy_words(snapshot->field+left,c->field+left,n*sizeof *c->field/2)
    READ_CLIP(top);READ_CLIP(bot);READ_CLIP(top2);READ_CLIP(bot2);READ_CLIP(z);READ_CLIP(z2);
#undef READ_CLIP
}

static bool amiga_scene_clip_matches(const AmigaSceneClip *snapshot,int left,int right)
{
    const ColumnClip *c=&g_renderer.clip;
    unsigned n=right-left;
#define CLIP_MATCH(field) amiga_scene_memeq(snapshot->field+left,c->field+left,n*sizeof *c->field)
    return CLIP_MATCH(top)&&CLIP_MATCH(bot)&&CLIP_MATCH(top2)&&CLIP_MATCH(bot2)&&CLIP_MATCH(z)&&CLIP_MATCH(z2);
#undef CLIP_MATCH
}

static void amiga_scene_clip_restore(const AmigaSceneClip *snapshot,int left,int right)
{
    ColumnClip *c=&g_renderer.clip;
    unsigned n=right-left;
#define RESTORE_CLIP(field) amiga_scene_copy_words(c->field+left,snapshot->field+left,n*sizeof *c->field/2)
    RESTORE_CLIP(top);RESTORE_CLIP(bot);RESTORE_CLIP(top2);RESTORE_CLIP(bot2);RESTORE_CLIP(z);RESTORE_CLIP(z2);
#undef RESTORE_CLIP
}

static unsigned amiga_scene_point_animation(const LevelState *level,int16_t point,int upper,int point_count)
{
    if(!level->point_brights || point<0 || point>=point_count)return 0;
    uint16_t encoded=rd16(level->point_brights+point*4+upper*2);
    unsigned anim=(encoded>>8)&15;
    return (int8_t)encoded>=0 && anim>=1 && anim<=3 ? 1u<<(anim-1):0;
}

/* Water reads previously drawn pixels and objects may be animated. End the
 * cached run at those entries, leaving their full original paths in place. */
static unsigned amiga_scene_scan(AmigaSceneGroup *entry,const LevelState *level,
                                 const uint8_t *start,int upper,int max_records)
{
    if(!level->graphics_byte_count)return 0;
    unsigned records=0,mask=0;
    int point_count=level_point_count(level);
    const uint8_t *p=start,*limit=level->graphics+level->graphics_byte_count;
    while(p+2<=limit && records<SCENE_GROUP_RECORDS && records<(unsigned)max_records) {
        int type=rd16(p);
        if(type<0 || type==4 || type==7 || type>13)break;
        if(type!=0 && type!=13 && type!=1 && type!=2 && type!=3 && type!=5 && type!=6 &&
           type!=8 && type!=9 && type!=10 && type!=11 && type!=12)break;
        if((type==1 || type==2 || (type>=8&&type<=11)) && p+6>limit)break;
        unsigned bytes=2+zone_gfx_entry_data_skip(type,p+2);
        if(bytes>(unsigned)(limit-p) || (unsigned)(p-start)+bytes>SCENE_GROUP_BYTES)break;
        if(type==0 || type==13) {
            mask|=amiga_scene_point_animation(level,rd16(p+2),upper,point_count);
            mask|=amiga_scene_point_animation(level,rd16(p+4),upper,point_count);
        } else if(type==1 || type==2) {
            unsigned sides=(bytes-14)/2;
            for(unsigned i=0;i<sides;++i)
                mask|=amiga_scene_point_animation(level,rd16(p+6+i*2),upper,point_count);
        }
        p+=bytes;
        ++records;
    }
    entry->bytes=(unsigned)(p-start);
    entry->records=records;
    entry->animation_mask=mask;
    if(records)memcpy(entry->stream,start,entry->bytes);
    return records;
}

/* The transient blast modifies only the zone and authored point brightness
 * words. Check the exact point indices used by the cached terrain records;
 * leave unaffected groups eligible and preserve unlit entries for later. */
static bool amiga_scene_flash_point(const LevelState *level,int point)
{
    if((unsigned)point>=BLAST_LIGHT_POINTS)return false;
    return (level->blast_light[0].active && level->blast_light[0].points[point]) ||
           (level->blast_light[1].active && level->blast_light[1].points[point]);
}

static bool amiga_scene_flash_points(const LevelState *level,const AmigaSceneGroup *entry)
{
    if(!level->point_brights)return false;
    const uint8_t *p=entry->stream;
    for(unsigned record=0;record<entry->records;++record) {
        int type=rd16(p);
        unsigned bytes=2+zone_gfx_entry_data_skip(type,p+2);
        if(type==0 || type==13) {
            if(amiga_scene_flash_point(level,rd16(p+2)) ||
               amiga_scene_flash_point(level,rd16(p+4)))return true;
        } else if(type==1 || type==2) {
            unsigned sides=(bytes-14)/2;
            for(unsigned i=0;i<sides;++i)
                if(amiga_scene_flash_point(level,rd16(p+6+i*2)))return true;
        }
        p+=bytes;
    }
    return false;
}

static void amiga_scene_replay_clip(AmigaSceneGroup *entry,RenderSliceContext *ctx,bool clip_matches)
{
    const AmigaSceneKey *key=&entry->key;
    if(!key->update_clip || (entry->ops_complete && !entry->op_count))return;
    if(clip_matches) {
        amiga_scene_clip_restore(&entry->after,key->slice_left,key->slice_right);
        return;
    }
    amiga_scene_clip_read(&entry->before,key->slice_left,key->slice_right);
    for(unsigned i=0;i<entry->op_count;++i) {
        const AmigaSceneClipOp *op=&entry->ops[i];
        renderer_wall_register_column(ctx,op->x,op->top,op->bot,op->z,op->left,op->right,&g_renderer.clip);
    }
    amiga_scene_clip_read(&entry->after,key->slice_left,key->slice_right);
    ++amiga_scene_clip_replays;
}

static void amiga_scene_replay(AmigaSceneGroup *entry,RenderSliceContext *ctx,bool clip_matches)
{
    const AmigaSceneRun *runs=entry->storage;
    const RendererPixel *source=runs?(const RendererPixel *)(runs+entry->run_count):NULL;
    RendererPixel *target=g_renderer.cw_buffer;
    for(unsigned i=0;i<entry->run_count;++i) {
        amiga_scene_copy_words(target+runs[i].offset,source,runs[i].count);
        source+=runs[i].count;
    }
    amiga_scene_replay_clip(entry,ctx,clip_matches);
    int slot=ctx->automap_stage_slot;
    unsigned old=g_automap_stage_counts[slot];
    if(entry->wall_count && automap_stage_ensure_slot_capacity(slot,old+entry->wall_count)) {
        memcpy(g_automap_stage_walls[slot]+old,entry->walls,entry->wall_count*sizeof *entry->walls);
        g_automap_stage_counts[slot]+=entry->wall_count;
    }
    ++amiga_scene_hits;
    amiga_scene_pixels+=entry->pixel_count;
}

/* Return the number of records consumed by a retained group, or start a
 * capture and leave parsing to the ordinary zone loop. The caller finishes
 * captures at the exact next record boundary. */
static unsigned amiga_scene_begin(RenderSliceContext *ctx,const LevelState *level,
    const uint8_t *start,int16_t zone,int upper,int32_t floor,int32_t roof,int brightness,
    int max_records,AmigaSceneCapture *capture,const uint8_t **skip_until)
{
    if(!amiga_scene_active || start<*skip_until || ctx->slice_left<0 || ctx->slice_right>SCENE_WIDTH ||
       ctx->top_clip<0 || ctx->bot_clip>=g_renderer.height || ctx->top_clip>ctx->bot_clip ||
       (ctx->wall_top_clip>=0 && ctx->wall_top_clip<ctx->top_clip) ||
       (ctx->wall_bot_clip>=0 && ctx->wall_bot_clip>ctx->bot_clip))return 0;
    int type=rd16(start);
    if(type<0 || type==4 || type==7)return 0;
    unsigned offset=(unsigned)(start-level->graphics);
    unsigned hash=(offset>>1)^(offset>>10)^(unsigned)zone*17u;
    unsigned slot=hash&(SCENE_GROUP_SLOTS-1);
    AmigaSceneGroup *entry=NULL;
    for(unsigned probe=0;probe<SCENE_GROUP_SLOTS;++probe) {
        AmigaSceneGroup *candidate=&amiga_scene_groups[(slot+probe)&(SCENE_GROUP_SLOTS-1)];
        if(candidate->generation!=amiga_scene_generation || (candidate->key.start==start &&
            candidate->key.zone==zone && candidate->key.upper==upper)) {
            entry=candidate;
            break;
        }
        ++amiga_scene_collisions;
    }
    if(!entry)return 0;
    bool same=entry->generation==amiga_scene_generation && entry->key.start==start &&
       entry->key.zone==zone && entry->key.upper==upper && entry->records &&
       offset+entry->bytes<=level->graphics_byte_count && amiga_scene_memeq(entry->stream,start,entry->bytes);
    bool flashing=level_blast_light_active(level);
    if(!same) {
        if(flashing)return 0;
        entry->generation=amiga_scene_generation;
        entry->observed=entry->ready=entry->rejected=false;
        entry->key.start=start;entry->key.zone=zone;entry->key.upper=upper;
        if(!amiga_scene_scan(entry,level,start,upper,max_records))return 0;
    }
    *skip_until=start+entry->bytes;
    if(entry->rejected)return 0;
    if(flashing && (!entry->ready || entry->key.brightness!=brightness ||
                    amiga_scene_flash_points(level,entry)))return 0;
    AmigaSceneKey key;
    memset(&key,0,sizeof key);
    key.start=start;key.zone=zone;key.upper=upper;
    key.zone_floor=floor;key.zone_roof=roof;key.brightness=brightness;
    key.left=ctx->left_clip;key.right=ctx->right_clip;key.top=ctx->top_clip;key.bot=ctx->bot_clip;
    key.wall_top=ctx->wall_top_clip;key.wall_bot=ctx->wall_bot_clip;
    key.slice_left=ctx->slice_left;key.slice_right=ctx->slice_right;
    key.update_clip=ctx->update_column_clip;key.foreground=ctx->foreground_floor_occlude_top!=NULL;
    for(unsigned i=0;i<3;++i)if(entry->animation_mask&(1u<<i))key.animation[i]=level->bright_anim_values[i];
    bool matches=same && entry->observed && amiga_scene_memeq(&entry->key,&key,sizeof key) &&
       (!key.foreground || amiga_scene_memeq(entry->foreground+key.slice_left,ctx->foreground_floor_occlude_top+key.slice_left,
                                   (key.slice_right-key.slice_left)*sizeof *entry->foreground));
    bool clip_matches=!key.update_clip || (entry->ready && entry->ops_complete && !entry->op_count) || amiga_scene_clip_matches(&entry->before,key.slice_left,key.slice_right);
    bool hit=matches && entry->ready && (clip_matches || entry->ops_complete);
    if(hit && amiga_verify_scene_cache && !clip_matches) {
        /* Compute the cached clip transformation, then restore the original
         * input so the reference path can independently check its result. */
        amiga_scene_replay_clip(entry,ctx,clip_matches);
        amiga_scene_clip_restore(&entry->before,key.slice_left,key.slice_right);
    }
    if(hit && !amiga_verify_scene_cache) {
        amiga_scene_replay(entry,ctx,clip_matches);
        return entry->records;
    }
    if(flashing && !hit)return 0;
    if(!matches || (entry->ready && !hit)) {
        ++amiga_scene_key_misses;
        entry->observed=true;
        entry->ready=false;
        memcpy(&entry->key,&key,sizeof key);
        if(key.foreground)memcpy(entry->foreground+key.slice_left,ctx->foreground_floor_occlude_top+key.slice_left,
                                (key.slice_right-key.slice_left)*sizeof *entry->foreground);
        if(key.update_clip)amiga_scene_clip_read(&entry->before,key.slice_left,key.slice_right);
        /* A changing door, animation or clip must draw normally until its
         * exact inputs recur. The first encounter establishes a candidate. */
        return 0;
    }
    /* Cache creation is optional work. Limit it during a frame that has
     * already used a substantial part of its rendering budget. */
    if(!hit && (amiga_scene_frame_captures>=SCENE_CAPTURES_PER_FRAME ||
                SDL_GetPerformanceCounter()>=amiga_scene_capture_deadline))return 0;
    if(!hit)++amiga_scene_frame_captures;
    if(hit && key.update_clip && entry->ops_complete && !entry->op_count)
        amiga_scene_clip_read(&entry->after,key.slice_left,key.slice_right);
    if(!hit && key.update_clip)amiga_scene_clip_read(&entry->before,key.slice_left,key.slice_right);
    amiga_scene_clip_count=0;
    amiga_scene_record_clip=key.update_clip;
    *capture=(AmigaSceneCapture){entry,start+entry->bytes,g_renderer.cw_buffer,
        g_automap_stage_counts[ctx->automap_stage_slot],hit};
    g_renderer.cw_buffer=amiga_scene_scratch;
    return 0;
}

static void amiga_scene_finish(RenderSliceContext *ctx,AmigaSceneCapture *capture)
{
    AmigaSceneGroup *entry=capture->entry;
    const AmigaSceneKey *key=&entry->key;
    g_renderer.cw_buffer=capture->target;
    amiga_scene_record_clip=false;
    unsigned runs=0,pixels=0;
    for(int y=key->top;y<=key->bot;++y) {
        const RendererPixel *row=amiga_scene_scratch+y*SCENE_WIDTH;
        for(int x=key->slice_left;x<key->slice_right;) {
            /* Empty portal regions are much larger than many of the wall
             * strips. Skip two unwritten pixels at a time. */
            while(x+1<key->slice_right && *(const uint32_t *)(row+x)==0x01010101u)x+=2;
            while(x<key->slice_right && row[x]==SCENE_UNWRITTEN)++x;
            int first=x;
            while(x+1<key->slice_right && row[x]!=SCENE_UNWRITTEN && row[x+1]!=SCENE_UNWRITTEN)x+=2;
            while(x<key->slice_right && row[x]!=SCENE_UNWRITTEN)++x;
            if(x>first) {
                unsigned count=x-first;
                amiga_scene_capture_runs[runs++]=(AmigaSceneRun){y*SCENE_WIDTH+first,count,0};
                pixels+=count;
            }
        }
    }
    unsigned wall_count=g_automap_stage_counts[ctx->automap_stage_slot]-capture->walls_before;
    unsigned bytes=runs*sizeof(AmigaSceneRun)+pixels*sizeof(RendererPixel);
    bool retain=wall_count<=SCENE_GROUP_RECORDS;
    if(!capture->verify && retain && bytes>entry->capacity) {
        if(amiga_scene_bytes-entry->capacity+bytes>SCENE_CACHE_LIMIT)retain=false;
        else {
            ab3d_aligned_free(entry->storage);
            amiga_scene_bytes-=entry->capacity;
            entry->storage=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,bytes);
            entry->capacity=entry->storage?bytes:0;
            amiga_scene_bytes+=entry->capacity;
            retain=entry->storage!=NULL;
        }
    }
    if(capture->verify && (runs!=entry->run_count || pixels!=entry->pixel_count || wall_count!=entry->wall_count ||
       (key->update_clip && !amiga_scene_clip_matches(&entry->after,key->slice_left,key->slice_right)))) {
        fprintf(stderr,"Static terrain cache mismatch in zone %d: coverage or clip state\n",key->zone);
        exit(1);
    }
    AmigaSceneRun *out_runs=entry->storage;
    RendererPixel *out_pixels=out_runs?(RendererPixel *)(out_runs+runs):NULL;
    /* Copy only the discovered runs, then make those pixels available for
     * the next capture. The scratch surface stays clear between groups. */
    for(unsigned index=0;index<runs;++index) {
        const AmigaSceneRun *run=&amiga_scene_capture_runs[index];
        unsigned count=run->count,offset=run->offset;
        RendererPixel *source=amiga_scene_scratch+offset;
        amiga_scene_copy_words(capture->target+offset,source,count);
        if(capture->verify) {
            if(out_runs[index].offset!=offset || out_runs[index].count!=count ||
               !amiga_scene_memeq(out_pixels,source,count*2)) {
                fprintf(stderr,"Static terrain cache pixel mismatch at row %u x %u\n",offset/SCENE_WIDTH,offset%SCENE_WIDTH);exit(1);
            }
            out_pixels+=count;
        } else if(retain) {
            out_runs[index]=*run;
            amiga_scene_copy_words(out_pixels,source,count);
            out_pixels+=count;
        }
        unsigned pairs=count/2;
        uint32_t clear=0x01010101u;
        if(pairs) {
            --pairs;
            __asm__ volatile("1: move.l %[clear],(%[dst])+\n\tdbra %[pairs],1b"
                : [dst] "+&a"(source),[pairs] "+&d"(pairs):[clear] "d"(clear):"cc","memory");
        }
        if(count&1)*source=SCENE_UNWRITTEN;
    }
    if(amiga_verify_scene_cache)for(unsigned p=0;p<SCENE_WIDTH*SCENE_HEIGHT;++p) {
        if(amiga_scene_scratch[p]!=SCENE_UNWRITTEN) {
            fprintf(stderr,"Static terrain cache write outside captured clip at %u\n",p);exit(1);
        }
    }
    if(capture->verify) {
        const AutomapStagedWall *actual=wall_count?g_automap_stage_walls[ctx->automap_stage_slot]+capture->walls_before:NULL;
        for(unsigned i=0;i<wall_count;++i) {
            const AutomapStagedWall *expected=&entry->walls[i];
            if(expected->gfx_off!=actual[i].gfx_off || expected->zone_id!=actual[i].zone_id ||
               expected->x1!=actual[i].x1 || expected->z1!=actual[i].z1 ||
               expected->x2!=actual[i].x2 || expected->z2!=actual[i].z2) {
                fprintf(stderr,"Static terrain cache automap mismatch\n");exit(1);
            }
        }
        ++amiga_scene_verified;
    } else if(retain) {
        entry->run_count=runs;entry->pixel_count=pixels;entry->wall_count=wall_count;
        entry->ops_complete=amiga_scene_clip_count<=AMIGA_SCENE_MAX_CLIP_OPS;
        entry->op_count=entry->ops_complete?amiga_scene_clip_count:0;
        unsigned op_bytes=entry->op_count*sizeof *entry->ops;
        if(op_bytes>entry->op_capacity) {
            if(amiga_scene_bytes-entry->op_capacity+op_bytes>SCENE_CACHE_LIMIT)entry->ops_complete=false;
            else {
                ab3d_aligned_free(entry->ops);
                amiga_scene_bytes-=entry->op_capacity;
                entry->ops=ab3d_aligned_alloc(AB3D_CACHE_LINE_SIZE,op_bytes);
                entry->op_capacity=entry->ops?op_bytes:0;
                amiga_scene_bytes+=entry->op_capacity;
                if(!entry->ops)entry->ops_complete=false;
            }
        }
        if(entry->ops_complete && op_bytes)memcpy(entry->ops,amiga_scene_clip_ops,op_bytes);
        if(wall_count)memcpy(entry->walls,g_automap_stage_walls[ctx->automap_stage_slot]+capture->walls_before,
                            wall_count*sizeof *entry->walls);
        if(key->update_clip)amiga_scene_clip_read(&entry->after,key->slice_left,key->slice_right);
        entry->ready=true;
        ++amiga_scene_captures;
    } else entry->rejected=true;
    capture->entry=NULL;
}
