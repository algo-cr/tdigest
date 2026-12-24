require "math"

# Merging centroid T-Digest (Dunning & Ertl) for bounded-memory distributed
# quantile and CDF estimation with compact little-endian `"TDG1"` binary
# serialization.
#
# ```
# require "tdigest"
#
# td = TDigest.new(compression: 100.0)
# 10_000.times { |i| td.add(i.to_f64) }
# td.quantile(0.50) # => ~5000.0
# td.quantile(0.99) # => ~9900.0
# td.cdf(5_000.0)   # => ~0.5
# ```
class TDigest
  # Current shard version.
  VERSION = "1.0.0"

  # Exception raised when deserializing invalid or corrupted `"TDG1"` payloads.
  class Error < Exception
  end

  # A weighted cluster of samples represented by their arithmetic mean and
  # cumulative weight.
  struct Centroid
    # Weighted arithmetic mean of samples in this centroid.
    property mean : Float64

    # Cumulative positive weight of samples in this centroid.
    property weight : Float64

    # Creates a new centroid with sample *mean* and *weight* (defaults to `1.0`).
    def initialize(@mean : Float64, @weight : Float64 = 1.0)
    end
  end

  # Little-endian 4-byte wire-format magic (`"TDG1"`).
  MAGIC = 0x5444_4731_u32

  # Serialized `"TDG1"` header size in bytes.
  HEADER_SIZE = 40

  # Compression parameter controlling accuracy vs. centroid count (higher values
  # retain more centroids for tighter tail accuracy).
  getter compression : Float64

  # Minimum observed sample value (`Float64::INFINITY` when empty).
  getter min : Float64 = Float64::INFINITY

  # Maximum observed sample value (`-Float64::INFINITY` when empty).
  getter max : Float64 = -Float64::INFINITY

  @centroids : Array(Centroid)
  @scratch : Array(Centroid)
  @buffer : Array(Centroid)
  @cum_weights : Array(Float64)
  @total_weight : Float64 = 0.0
  @max_buffer_size : Int32
  @all_unit_weight : Bool = true
  @cum_dirty : Bool = true
  @trig_ready : Bool = false
  @cos_delta : Float64 = 0.0
  @sin_delta : Float64 = 0.0
  @use_trig_fast_path : Bool = false

  # Creates an empty `TDigest` with the given *compression* parameter (defaults
  # to `100.0`). Raises `ArgumentError` if *compression* is non-positive or
  # non-finite.
  def initialize(@compression : Float64 = 100.0)
    if @compression <= 0.0 || @compression.nan? || @compression.infinite?
      raise ArgumentError.new("TDigest compression must be finite and > 0")
    end
    @max_buffer_size = Math.max(500, (@compression * 5.0).to_i32)
    @centroids = [] of Centroid
    @scratch = [] of Centroid
    @buffer = [] of Centroid
    @cum_weights = [] of Float64
  end

  # :nodoc:
  protected def initialize(
    @compression : Float64,
    @min : Float64,
    @max : Float64,
    @total_weight : Float64,
    @max_buffer_size : Int32,
    @all_unit_weight : Bool,
    @centroids : Array(Centroid),
    @buffer : Array(Centroid),
  )
    @scratch = [] of Centroid
    @cum_weights = [] of Float64
    @cum_dirty = true
    @trig_ready = false
  end

  # Returns the total accumulated sample weight.
  def count : Float64
    @total_weight
  end

  # Returns `true` if no valid samples have been added.
  def empty? : Bool
    @total_weight == 0.0
  end

  # Compresses any buffered samples and returns the current centroid count.
  def centroid_count : Int32
    compress! unless @buffer.empty?
    @centroids.size
  end

  # Adds a sample `value` with positive finite `weight` (defaults to `1.0`).
  # Non-finite values (`NaN`, `+/-Infinity`) and non-positive or non-finite
  # weights are silently ignored.
  @[AlwaysInline]
  def add(value : Float64, weight : Float64 = 1.0) : Nil
    return unless value.abs < Float64::INFINITY && weight > 0.0 && weight < Float64::INFINITY
    @min = value if value < @min
    @max = value if value > @max
    @total_weight += weight
    @buffer << Centroid.new(value, weight)
    compress! if @buffer.size >= @max_buffer_size
  end

  # Merges all centroids from `other` into `self` and compresses the result.
  def merge(other : TDigest) : self
    return self if other.empty?
    if same?(other)
      compress! unless @buffer.empty?
      other_centroids = @centroids.dup
      @total_weight += @total_weight
      merge_sorted_into_centroids(@centroids, other_centroids)
      return self
    end

    other.compress! unless other.buffer_empty?
    @min = other.min if other.min < @min
    @max = other.max if other.max > @max
    other_centroids = other.centroids_internal

    if @buffer.empty?
      @total_weight += other.count
      merge_sorted_into_centroids(@centroids, other_centroids)
    else
      other_centroids.each do |c|
        @buffer << c
        @total_weight += c.weight
      end
      compress!
    end
    self
  end

  # Merges buffered samples into the compressed centroid list using the
  # arcsine scale function `k(q)`.
  def compress! : Nil
    buf_len = @buffer.size
    return if buf_len == 0

    sort_centroids!(@buffer.to_unsafe, buf_len)
    merge_sorted_into_centroids(@centroids, @buffer)
    @buffer.clear
  end

  # Estimates the value at quantile `q` in `[0.0, 1.0]`.
  # Returns `Float64::NAN` when empty or when `q` is `NaN`.
  def quantile(q : Float64) : Float64
    compress! unless @buffer.empty?
    n = @centroids.size
    return Float64::NAN if n == 0 || q.nan?
    return @min if q <= 0.0
    return @max if q >= 1.0
    c_ptr = @centroids.to_unsafe
    return c_ptr[0].mean if n == 1

    # When no centroids were merged (all unit weight), compute exact linear interpolation
    # matching standard continuous percentile definitions on small datasets.
    if @all_unit_weight
      pos = q * (n - 1)
      lo = pos.floor.to_i32
      hi = pos.ceil.to_i32
      return c_ptr[lo].mean if lo == hi
      frac = pos - lo
      return c_ptr[lo].mean + (c_ptr[hi].mean - c_ptr[lo].mean) * frac
    end

    ensure_cum_weights! if @cum_dirty

    index = q * @total_weight
    cum_ptr = @cum_weights.to_unsafe

    first = c_ptr[0]
    first_half = cum_ptr[0]
    if index < first_half
      return @min if first.weight <= 1.0
      return @min + (first.mean - @min) * (index / first_half)
    end

    last = c_ptr[n - 1]
    last_cum = cum_ptr[n - 1]
    if index > last_cum
      return @max if last.weight <= 1.0
      rem = @total_weight - index
      return @max - (@max - last.mean) * (rem / (last.weight * 0.5))
    end

    # Binary search for smallest hi in 1..(n - 1) with cum_ptr[hi] >= index.
    lo = 1
    hi = n - 1
    while lo < hi
      mid = (lo + hi) >> 1
      if cum_ptr[mid] < index
        lo = mid + 1
      else
        hi = mid
      end
    end

    i = lo - 1
    c1 = c_ptr[i]
    c2 = c_ptr[lo]
    w_before = cum_ptr[i]
    dw = cum_ptr[lo] - w_before
    frac = dw > 0.0 ? (index - w_before) / dw : 0.5
    c1.mean + (c2.mean - c1.mean) * frac
  end

  # Evaluates multiple quantiles after compressing once.
  def quantiles(qs : Enumerable(Float64)) : Array(Float64)
    compress! unless @buffer.empty?
    qs.map { |q| quantile(q) }
  end

  # Estimates the cumulative distribution function `P(X <= x)` in `[0.0, 1.0]`.
  # Returns `Float64::NAN` when empty or when `x` is `NaN`.
  def cdf(x : Float64) : Float64
    compress! unless @buffer.empty?
    n = @centroids.size
    return Float64::NAN if n == 0 || x.nan?
    return 0.0 if x < @min
    return 1.0 if x >= @max
    return 0.5 if n == 1

    ensure_cum_weights! if @cum_dirty

    c_ptr = @centroids.to_unsafe
    cum_ptr = @cum_weights.to_unsafe

    first = c_ptr[0]
    if x < first.mean
      span = first.mean - @min
      return 0.0 if span <= 0.0
      return (((x - @min) / span) * cum_ptr[0] / @total_weight).clamp(0.0, 1.0)
    end

    last = c_ptr[n - 1]
    if x >= last.mean
      span = @max - last.mean
      return 1.0 if span <= 0.0
      return (1.0 - ((@max - x) / span) * (last.weight * 0.5) / @total_weight).clamp(0.0, 1.0)
    end

    # Binary search for smallest hi in 1..(n - 1) with c_ptr[hi].mean > x.
    lo = 1
    hi = n - 1
    while lo < hi
      mid = (lo + hi) >> 1
      if c_ptr[mid].mean <= x
        lo = mid + 1
      else
        hi = mid
      end
    end

    i = lo - 1
    c1 = c_ptr[i]
    c2 = c_ptr[lo]
    dw = (c1.weight + c2.weight) * 0.5
    span = c2.mean - c1.mean
    frac = span > 0.0 ? (x - c1.mean) / span : 0.5
    ((cum_ptr[i] + dw * frac) / @total_weight).clamp(0.0, 1.0)
  end

  # Resets the digest to an empty state while retaining `compression`.
  def clear : self
    @centroids.clear
    @buffer.clear
    @cum_weights.clear
    @total_weight = 0.0
    @min = Float64::INFINITY
    @max = -Float64::INFINITY
    @all_unit_weight = true
    @cum_dirty = true
    self
  end

  # Returns a deep copy of this digest.
  def dup : TDigest
    TDigest.new(
      @compression,
      @min,
      @max,
      @total_weight,
      @max_buffer_size,
      @all_unit_weight,
      @centroids.dup,
      @buffer.dup,
    )
  end

  # Returns `true` if `other` has the same compression, bounds, weight, and
  # compressed centroids.
  def ==(other : TDigest) : Bool
    return true if same?(other)
    compress! unless @buffer.empty?
    other.compress! unless other.buffer_empty?
    @compression == other.compression &&
      @total_weight == other.count &&
      @min == other.min &&
      @max == other.max &&
      @centroids == other.centroids_internal
  end

  # Compact little-endian `"TDG1"` binary encoding:
  # `[MAGIC:u32][compression:f64][min:f64][max:f64][total_weight:f64][n:u32]([mean:f64][weight:f64])*`
  def serialize : Bytes
    compress! unless @buffer.empty?
    n = @centroids.size
    total_bytes = HEADER_SIZE + n * 16
    {% if flag?(:big_endian) %}
      io = IO::Memory.new(total_bytes)
      io.write_bytes(MAGIC, IO::ByteFormat::LittleEndian)
      io.write_bytes(@compression, IO::ByteFormat::LittleEndian)
      io.write_bytes(@min, IO::ByteFormat::LittleEndian)
      io.write_bytes(@max, IO::ByteFormat::LittleEndian)
      io.write_bytes(@total_weight, IO::ByteFormat::LittleEndian)
      io.write_bytes(n.to_u32, IO::ByteFormat::LittleEndian)
      @centroids.each do |c|
        io.write_bytes(c.mean, IO::ByteFormat::LittleEndian)
        io.write_bytes(c.weight, IO::ByteFormat::LittleEndian)
      end
      io.to_slice
    {% else %}
      raw = Pointer(UInt8).malloc(total_bytes)
      magic = MAGIC
      comp = @compression
      min_v = @min
      max_v = @max
      total_w = @total_weight
      n_u32 = n.to_u32
      Intrinsics.memcpy(raw.as(Void*), pointerof(magic).as(Void*), 4_u64, false)
      Intrinsics.memcpy((raw + 4).as(Void*), pointerof(comp).as(Void*), 8_u64, false)
      Intrinsics.memcpy((raw + 12).as(Void*), pointerof(min_v).as(Void*), 8_u64, false)
      Intrinsics.memcpy((raw + 20).as(Void*), pointerof(max_v).as(Void*), 8_u64, false)
      Intrinsics.memcpy((raw + 28).as(Void*), pointerof(total_w).as(Void*), 8_u64, false)
      Intrinsics.memcpy((raw + 36).as(Void*), pointerof(n_u32).as(Void*), 4_u64, false)
      if n > 0
        Intrinsics.memcpy((raw + HEADER_SIZE).as(Void*), @centroids.to_unsafe.as(Void*), (n.to_u64! * 16_u64), false)
      end
      Bytes.new(raw, total_bytes)
    {% end %}
  end

  # Deserializes a `"TDG1"` binary payload produced by `#serialize`.
  # Raises `TDigest::Error` on truncated, corrupted, or invalid payloads.
  def self.deserialize(bytes : Bytes) : TDigest
    if bytes.size < HEADER_SIZE
      raise Error.new("Truncated TDigest payload: expected at least #{HEADER_SIZE} bytes, got #{bytes.size}")
    end

    magic = 0_u32
    compression = 0.0
    min_v = 0.0
    max_v = 0.0
    total_w = 0.0
    n_u32 = 0_u32
    {% if flag?(:big_endian) %}
      io = IO::Memory.new(bytes, writable: false)
      magic = io.read_bytes(UInt32, IO::ByteFormat::LittleEndian)
      compression = io.read_bytes(Float64, IO::ByteFormat::LittleEndian)
      min_v = io.read_bytes(Float64, IO::ByteFormat::LittleEndian)
      max_v = io.read_bytes(Float64, IO::ByteFormat::LittleEndian)
      total_w = io.read_bytes(Float64, IO::ByteFormat::LittleEndian)
      n_u32 = io.read_bytes(UInt32, IO::ByteFormat::LittleEndian)
    {% else %}
      ptr = bytes.to_unsafe
      Intrinsics.memcpy(pointerof(magic).as(Void*), ptr.as(Void*), 4_u64, false)
      Intrinsics.memcpy(pointerof(compression).as(Void*), (ptr + 4).as(Void*), 8_u64, false)
      Intrinsics.memcpy(pointerof(min_v).as(Void*), (ptr + 12).as(Void*), 8_u64, false)
      Intrinsics.memcpy(pointerof(max_v).as(Void*), (ptr + 20).as(Void*), 8_u64, false)
      Intrinsics.memcpy(pointerof(total_w).as(Void*), (ptr + 28).as(Void*), 8_u64, false)
      Intrinsics.memcpy(pointerof(n_u32).as(Void*), (ptr + 36).as(Void*), 4_u64, false)
    {% end %}

    raise Error.new("Invalid TDigest magic: 0x#{magic.to_s(16)}") unless magic == MAGIC

    if compression <= 0.0 || compression.nan? || compression.infinite?
      raise Error.new("Invalid TDigest compression: #{compression}")
    end

    if min_v.nan? || max_v.nan?
      raise Error.new("Invalid TDigest bounds: min=#{min_v}, max=#{max_v}")
    end

    if total_w < 0.0 || total_w.nan? || total_w.infinite?
      raise Error.new("Invalid TDigest total weight: #{total_w}")
    end

    expected_size = HEADER_SIZE.to_u64 + n_u32.to_u64 * 16_u64
    unless bytes.size.to_u64 == expected_size
      raise Error.new("Invalid TDigest payload size: expected #{expected_size} bytes for #{n_u32} centroids, got #{bytes.size}")
    end

    if n_u32 == 0_u32 && total_w > 0.0
      raise Error.new("Invalid TDigest state: zero centroids with positive total weight #{total_w}")
    end
    if n_u32 > 0_u32 && (total_w == 0.0 || min_v.infinite? || max_v.infinite? || min_v > max_v)
      raise Error.new("Invalid TDigest state: non-empty centroids with invalid bounds or total weight")
    end

    n = n_u32.to_i32
    all_unit = true

    if n > 0
      {% if flag?(:big_endian) %}
        io = IO::Memory.new(bytes + HEADER_SIZE, writable: false)
        centroids = Array(Centroid).new(n) do
          m = io.read_bytes(Float64, IO::ByteFormat::LittleEndian)
          w = io.read_bytes(Float64, IO::ByteFormat::LittleEndian)
          unless m.abs < Float64::INFINITY && w > 0.0 && w < Float64::INFINITY
            raise Error.new("Invalid TDigest centroid: mean=#{m}, weight=#{w}")
          end
          all_unit = false if w != 1.0
          Centroid.new(m, w)
        end
      {% else %}
        centroids = Array(Centroid).build(n) do |dst|
          Intrinsics.memcpy(dst.as(Void*), (bytes.to_unsafe + HEADER_SIZE).as(Void*), (n.to_u64! * 16_u64), false)
          i = 0
          while i < n
            c = dst[i]
            m = c.mean
            w = c.weight
            unless m.abs < Float64::INFINITY && w > 0.0 && w < Float64::INFINITY
              raise Error.new("Invalid TDigest centroid: mean=#{m}, weight=#{w}")
            end
            all_unit = false if w != 1.0
            i += 1
          end
          n
        end
      {% end %}
    else
      centroids = [] of Centroid
    end

    max_buf = Math.max(500, (compression * 5.0).to_i32)
    TDigest.new(
      compression,
      min_v,
      max_v,
      total_w,
      max_buf,
      all_unit,
      centroids,
      [] of Centroid,
    )
  end

  # :nodoc:
  protected def centroids_internal : Array(Centroid)
    @centroids
  end

  # :nodoc:
  protected def buffer_empty? : Bool
    @buffer.empty?
  end

  private def ensure_cum_weights! : Nil
    n = @centroids.size
    @cum_weights.clear
    if n > 0
      c_ptr = @centroids.to_unsafe
      cum = 0.0
      i = 0
      while i < n
        w = c_ptr[i].weight
        @cum_weights << (cum + w * 0.5)
        cum += w
        i += 1
      end
    end
    @cum_dirty = false
  end

  private def ensure_trig! : Nil
    delta = (2.0 * Math::PI) / @compression
    @cos_delta = Math.cos(delta)
    @sin_delta = Math.sin(delta)
    @use_trig_fast_path = @compression > 2.0
    @trig_ready = true
  end

  # Two-way merges two already-sorted centroid lists (`a` and `b`) directly
  # into `@scratch` using the arcsine scale function, then swaps `@centroids`
  # and `@scratch` with zero heap allocations in steady state.
  private def merge_sorted_into_centroids(a : Array(Centroid), b : Array(Centroid)) : Nil
    a_len = a.size
    b_len = b.size
    return if a_len == 0 && b_len == 0

    ensure_trig! unless @trig_ready

    a_ptr = a.to_unsafe
    b_ptr = b.to_unsafe

    total = @total_weight
    inv_total = 1.0 / total

    dst = @scratch
    dst.clear

    ia = 0
    ib = 0

    # Pick the minimum first centroid.
    if ia < a_len && (ib >= b_len || a_ptr[ia].mean <= b_ptr[ib].mean)
      first = a_ptr[ia]
      ia += 1
    else
      first = b_ptr[ib]
      ib += 1
    end

    # Anchor-shifted cluster accumulation: avoids an fdiv per sample, emitting
    # only a single division when finalizing each centroid.
    anchor = first.mean
    delta_sum = 0.0
    cur_weight = first.weight
    weight_so_far = 0.0
    weight_limit = next_q_limit(0.0) * total
    all_unit = true

    while ia < a_len && ib < b_len
      if a_ptr[ia].mean <= b_ptr[ib].mean
        c = a_ptr[ia]
        ia += 1
      else
        c = b_ptr[ib]
        ib += 1
      end

      proposed = weight_so_far + cur_weight + c.weight
      if proposed <= weight_limit
        delta_sum += (c.mean - anchor) * c.weight
        cur_weight += c.weight
      else
        dst << Centroid.new(anchor + delta_sum / cur_weight, cur_weight)
        all_unit = false if cur_weight != 1.0
        weight_so_far += cur_weight
        weight_limit = next_q_limit(weight_so_far * inv_total) * total
        anchor = c.mean
        delta_sum = 0.0
        cur_weight = c.weight
      end
    end

    while ia < a_len
      c = a_ptr[ia]
      ia += 1
      proposed = weight_so_far + cur_weight + c.weight
      if proposed <= weight_limit
        delta_sum += (c.mean - anchor) * c.weight
        cur_weight += c.weight
      else
        dst << Centroid.new(anchor + delta_sum / cur_weight, cur_weight)
        all_unit = false if cur_weight != 1.0
        weight_so_far += cur_weight
        weight_limit = next_q_limit(weight_so_far * inv_total) * total
        anchor = c.mean
        delta_sum = 0.0
        cur_weight = c.weight
      end
    end

    while ib < b_len
      c = b_ptr[ib]
      ib += 1
      proposed = weight_so_far + cur_weight + c.weight
      if proposed <= weight_limit
        delta_sum += (c.mean - anchor) * c.weight
        cur_weight += c.weight
      else
        dst << Centroid.new(anchor + delta_sum / cur_weight, cur_weight)
        all_unit = false if cur_weight != 1.0
        weight_so_far += cur_weight
        weight_limit = next_q_limit(weight_so_far * inv_total) * total
        anchor = c.mean
        delta_sum = 0.0
        cur_weight = c.weight
      end
    end

    dst << Centroid.new(anchor + delta_sum / cur_weight, cur_weight)
    all_unit = false if cur_weight != 1.0

    @all_unit_weight = all_unit
    @cum_dirty = true
    @total_weight = weight_so_far + cur_weight
    @scratch = @centroids
    @centroids = dst
  end

  # Computes `scale_q(scale_k(q) + 1.0)` using the exact trigonometric identity:
  # `sin(asin(2q - 1) + delta) = (2q - 1)*cos(delta) + 2*sqrt(q*(1 - q))*sin(delta)`
  # avoiding `Math.asin` and `Math.sin` in the compression hot loop.
  @[AlwaysInline]
  private def next_q_limit(q : Float64) : Float64
    clamped = q < 0.0 ? 0.0 : (q > 1.0 ? 1.0 : q)
    if @use_trig_fast_path
      s = 2.0 * clamped - 1.0
      return 1.0 if s >= @cos_delta
      c = 2.0 * Math.sqrt(clamped * (1.0 - clamped))
      ((s * @cos_delta + c * @sin_delta) + 1.0) * 0.5
    else
      k_limit = (@compression / (2.0 * Math::PI)) * Math.asin(2.0 * clamped - 1.0) + 1.0
      max_k = @compression * 0.25
      return 1.0 if k_limit >= max_k
      return 0.0 if k_limit <= -max_k
      (Math.sin(2.0 * Math::PI * k_limit / @compression) + 1.0) * 0.5
    end
  end

  # Fast in-place introsort (median-of-3 quicksort + insertion sort + heapsort
  # fallback) on `Pointer(Centroid)` ordered by finite `mean`.
  private def sort_centroids!(ptr : Pointer(Centroid), n : Int32) : Nil
    return if n <= 1
    depth_limit = (64 - n.leading_zeros_count) << 1
    introsort_centroids(ptr, 0, n - 1, depth_limit)
  end

  private def introsort_centroids(ptr : Pointer(Centroid), lo : Int32, hi : Int32, depth_limit : Int32) : Nil
    while hi - lo > 24
      if depth_limit == 0
        heapsort_centroids(ptr + lo, hi - lo + 1)
        return
      end
      depth_limit -= 1

      # Median-of-three pivot selection
      mid = (lo + hi) >> 1
      if ptr[mid].mean < ptr[lo].mean
        ptr[lo], ptr[mid] = ptr[mid], ptr[lo]
      end
      if ptr[hi].mean < ptr[lo].mean
        ptr[lo], ptr[hi] = ptr[hi], ptr[lo]
      end
      if ptr[hi].mean < ptr[mid].mean
        ptr[mid], ptr[hi] = ptr[hi], ptr[mid]
      end

      pivot = ptr[mid].mean
      i = lo
      j = hi
      loop do
        while ptr[i].mean < pivot
          i += 1
        end
        while ptr[j].mean > pivot
          j -= 1
        end
        break if i >= j
        ptr[i], ptr[j] = ptr[j], ptr[i]
        i += 1
        j -= 1
      end

      # Recurse on smaller half, iterate on larger half to bound stack depth.
      if j - lo < hi - j
        introsort_centroids(ptr, lo, j, depth_limit)
        lo = j + 1
      else
        introsort_centroids(ptr, j + 1, hi, depth_limit)
        hi = j
      end
    end

    # Insertion sort on small partition [lo..hi]
    i = lo + 1
    while i <= hi
      key = ptr[i]
      km = key.mean
      j = i - 1
      while j >= lo && ptr[j].mean > km
        ptr[j + 1] = ptr[j]
        j -= 1
      end
      ptr[j + 1] = key
      i += 1
    end
  end

  private def heapsort_centroids(ptr : Pointer(Centroid), n : Int32) : Nil
    start = (n >> 1) - 1
    while start >= 0
      sift_down_centroids(ptr, start, n)
      start -= 1
    end
    fin = n - 1
    while fin > 0
      ptr[0], ptr[fin] = ptr[fin], ptr[0]
      sift_down_centroids(ptr, 0, fin)
      fin -= 1
    end
  end

  private def sift_down_centroids(ptr : Pointer(Centroid), root : Int32, n : Int32) : Nil
    loop do
      child = (root << 1) + 1
      break if child >= n
      right = child + 1
      if right < n && ptr[child].mean < ptr[right].mean
        child = right
      end
      break unless ptr[root].mean < ptr[child].mean
      ptr[root], ptr[child] = ptr[child], ptr[root]
      root = child
    end
  end
end
