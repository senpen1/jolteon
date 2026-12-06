// 2-level BLAS/TLAS instanced traversal with hardware visibility masks and per-instance opacity flags.
bool hw_closest(RaytracingAccelerationStructure accel, bool has_alpha_mask,
                StructuredBuffer<GpuVertex> verts, StructuredBuffer<uint> tri_indices,
                StructuredBuffer<uint> tri_mats, StructuredBuffer<GpuInstance> instances,
                StructuredBuffer<GpuMaterial> mats,
                StructuredBuffer<GpuTexDesc> descs, StructuredBuffer<uint8_t> pixels,
                float3 origin, float3 direction, float t_min, float t_max,
                out HitInfo best, bool shadow_ray = false, uint ray_mask = MASK_ALL_VISIBLE) {
    RayDesc ray = {origin, t_min, direction, t_max};
    RayQuery<RAY_FLAG_NONE> query;
    uint mask = shadow_ray ? (ray_mask & MASK_ALL_SHADOW) : ray_mask;
    uint flags = has_alpha_mask ? RAY_FLAG_NONE : RAY_FLAG_FORCE_OPAQUE;
    query.TraceRayInline(accel, flags, mask, ray);
    while (query.Proceed()) {
        if (tri_passes_alpha_mask(query.CandidateInstanceIndex(), query.CandidatePrimitiveIndex(),
                                  query.CandidateTriangleBarycentrics(),
                                  verts, tri_indices, tri_mats, instances, mats, descs, pixels)) {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    best = {};
    best.inst_id = INVALID_PRIM;
    best.prim_id = INVALID_PRIM;
    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return false;
    best.t = query.CommittedRayT();
    best.inst_id = query.CommittedInstanceIndex();
    best.prim_id = query.CommittedPrimitiveIndex();
    float2 bary = query.CommittedTriangleBarycentrics();
    best.u = bary.x;
    best.v = bary.y;
    return true;
}

bool hw_occluded(RaytracingAccelerationStructure accel, bool has_alpha_mask,
                 StructuredBuffer<GpuVertex> verts, StructuredBuffer<uint> tri_indices,
                 StructuredBuffer<uint> tri_mats, StructuredBuffer<GpuInstance> instances,
                 StructuredBuffer<GpuMaterial> mats,
                 StructuredBuffer<GpuTexDesc> descs, StructuredBuffer<uint8_t> pixels,
                 float3 origin, float3 direction, float t_min, float t_max,
                 uint ray_mask = MASK_ALL_SHADOW) {
    RayDesc ray = {origin, t_min, direction, t_max};
    if (!has_alpha_mask) {
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> query;
        query.TraceRayInline(accel, RAY_FLAG_FORCE_OPAQUE, ray_mask, ray);
        query.Proceed();
        return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    }
    // Two-stage mask-aware reject: solid blockers terminate on first hit without touching alpha-masked instances.
    uint solid_mask = ray_mask & (MASK_OPAQUE_SHADOW | MASK_TRANS_SHADOW);
    if (solid_mask != 0u) {
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> q_solid;
        q_solid.TraceRayInline(accel, RAY_FLAG_FORCE_OPAQUE, solid_mask, ray);
        q_solid.Proceed();
        if (q_solid.CommittedStatus() == COMMITTED_TRIANGLE_HIT) return true;
    }
    uint alpha_mask = ray_mask & MASK_ALPHA_SHADOW;
    if (alpha_mask == 0u) return false;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
    query.TraceRayInline(accel, RAY_FLAG_NONE, alpha_mask, ray);
    while (query.Proceed()) {
        if (tri_passes_alpha_mask(query.CandidateInstanceIndex(), query.CandidatePrimitiveIndex(),
                                  query.CandidateTriangleBarycentrics(),
                                  verts, tri_indices, tri_mats, instances, mats, descs, pixels)) {
            query.CommitNonOpaqueTriangleHit();
            break;
        }
    }
    return query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}
