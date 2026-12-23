require "math"

# Merging centroid T-Digest (Dunning & Ertl) for bounded-memory distributed
# quantile and CDF estimation with compact little-endian `"TDG1"` binary
# serialization.
class TDigest
  VERSION = "0.1.0"

  # Exception raised when deserializing invalid or corrupted `"TDG1"` payloads.
  class Error < Exception
  end

  # A weighted cluster of samples represented by their arithmetic mean and
  # cumulative weight.
  struct Centroid
    property mean : Float64
    property weight : Float64

    def initialize(@mean : Float64, @weight : Float64 = 1.0)
    end
  end

  MAGIC       = 0x5444_4731_u32 # "TDG1"
  HEADER_SIZE =              40

  getter compression : Float64
  getter min : Float64 = Float64::INFINITY
  getter max : Float64 = -Float64::INFINITY

  @centroids : Array(Centroid)
  @buffer : Array(Centroid)
  @total_weight : Float64 = 0.0
  @max_buffer_size : Int32

  def initialize(@compression : Float64 = 100.0)
    if @compression <= 0.0 || @compression.nan? || @compression.infinite?
      raise ArgumentError.new("TDigest compression must be finite and > 0")
    end
    @centroids = [] of Centroid
    @buffer = [] of Centroid
    @max_buffer_size = Math.max(500, (@compression * 5.0).to_i32)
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
    compress!
    @centroids.size
  end

  # Adds a sample `value` with positive finite `weight` (defaults to `1.0`).
  # Non-finite values (`NaN`, `+/-Infinity`) and non-positive or non-finite
  # weights are silently ignored.
  def add(value : Float64, weight : Float64 = 1.0) : Nil
    return if value.nan? || value.infinite? || weight <= 0.0 || weight.nan? || weight.infinite?
    @min = value if value < @min
    @max = value if value > @max
    @total_weight += weight
    @buffer << Centroid.new(value, weight)
    compress! if @buffer.size >= @max_buffer_size
  end

  # Merges all centroids from `other` into `self` and compresses the result.
  def merge(other : TDigest) : self
    return self if other.empty?
    other.compress!
    @min = other.min if other.min < @min
    @max = other.max if other.max > @max
    other.centroids_internal.each do |c|
      @buffer << c
      @total_weight += c.weight
    end
    compress!
    self
  end

  # Merges buffered samples into the compressed centroid list using the
  # arcsine scale function `k(q)`.
  def compress! : Nil
    return if @buffer.empty?

    all = Array(Centroid).new(@centroids.size + @buffer.size)
    all.concat(@centroids)
    all.concat(@buffer)
    @buffer.clear
    @centroids.clear
    return if all.empty?

    all.sort_by!(&.mean)

    total = 0.0
    all.each { |c| total += c.weight }
    @total_weight = total

    cur_mean = all[0].mean
    cur_weight = all[0].weight
    weight_so_far = 0.0
    k_limit = scale_k(0.0) + 1.0
    q_limit = scale_q(k_limit)

    i = 1
    while i < all.size
      c = all[i]
      proposed = weight_so_far + cur_weight + c.weight
      if proposed / total <= q_limit
        new_weight = cur_weight + c.weight
        cur_mean = cur_mean + (c.mean - cur_mean) * (c.weight / new_weight)
        cur_weight = new_weight
      else
        @centroids << Centroid.new(cur_mean, cur_weight)
        weight_so_far += cur_weight
        k_limit = scale_k(weight_so_far / total) + 1.0
        q_limit = scale_q(k_limit)
        cur_mean = c.mean
        cur_weight = c.weight
      end
      i += 1
    end
    @centroids << Centroid.new(cur_mean, cur_weight)
  end

  # Estimates the value at quantile `q` in `[0.0, 1.0]`.
  # Returns `Float64::NAN` when empty or when `q` is `NaN`.
  def quantile(q : Float64) : Float64
    compress!
    return Float64::NAN if @centroids.empty? || q.nan?
    return @min if q <= 0.0
    return @max if q >= 1.0
    return @centroids[0].mean if @centroids.size == 1

    # When no centroids were merged (all unit weight), compute exact linear interpolation
    # matching standard continuous percentile definitions on small datasets.
    if @centroids.all? { |c| c.weight == 1.0 }
      pos = q * (@centroids.size - 1)
      lo = pos.floor.to_i32
      hi = pos.ceil.to_i32
      return @centroids[lo].mean if lo == hi
      frac = pos - lo
      return @centroids[lo].mean + (@centroids[hi].mean - @centroids[lo].mean) * frac
    end

    index = q * @total_weight

    first = @centroids[0]
    if index < first.weight * 0.5
      return @min if first.weight <= 1.0
      return @min + (first.mean - @min) * (index / (first.weight * 0.5))
    end

    last = @centroids[-1]
    if index > @total_weight - last.weight * 0.5
      return @max if last.weight <= 1.0
      rem = @total_weight - index
      return @max - (@max - last.mean) * (rem / (last.weight * 0.5))
    end

    weight_so_far = first.weight * 0.5
    i = 0
    while i < @centroids.size - 1
      c1 = @centroids[i]
      c2 = @centroids[i + 1]
      dw = (c1.weight + c2.weight) * 0.5
      if weight_so_far + dw >= index
        frac = dw > 0.0 ? (index - weight_so_far) / dw : 0.5
        return c1.mean + (c2.mean - c1.mean) * frac
      end
      weight_so_far += dw
      i += 1
    end

    last.mean
  end

  # Evaluates multiple quantiles after compressing once.
  def quantiles(qs : Enumerable(Float64)) : Array(Float64)
    compress!
    qs.map { |q| quantile(q) }
  end

  # Estimates the cumulative distribution function `P(X <= x)` in `[0.0, 1.0]`.
  # Returns `Float64::NAN` when empty or when `x` is `NaN`.
  def cdf(x : Float64) : Float64
    compress!
    return Float64::NAN if @centroids.empty? || x.nan?
    return 0.0 if x < @min
    return 1.0 if x >= @max
    return 0.5 if @centroids.size == 1

    first = @centroids[0]
    if x < first.mean
      span = first.mean - @min
      return 0.0 if span <= 0.0
      return (((x - @min) / span) * (first.weight * 0.5) / @total_weight).clamp(0.0, 1.0)
    end

    last = @centroids[-1]
    if x >= last.mean
      span = @max - last.mean
      return 1.0 if span <= 0.0
      return (1.0 - ((@max - x) / span) * (last.weight * 0.5) / @total_weight).clamp(0.0, 1.0)
    end

    weight_so_far = first.weight * 0.5
    i = 0
    while i < @centroids.size - 1
      c1 = @centroids[i]
      c2 = @centroids[i + 1]
      dw = (c1.weight + c2.weight) * 0.5
      if x < c2.mean
        span = c2.mean - c1.mean
        frac = span > 0.0 ? (x - c1.mean) / span : 0.5
        return ((weight_so_far + dw * frac) / @total_weight).clamp(0.0, 1.0)
      end
      weight_so_far += dw
      i += 1
    end

    1.0
  end

  # Resets the digest to an empty state while retaining `compression`.
  def clear : self
    @centroids.clear
    @buffer.clear
    @total_weight = 0.0
    @min = Float64::INFINITY
    @max = -Float64::INFINITY
    self
  end

  # Returns a deep copy of this digest.
  def dup : TDigest
    copy = TDigest.new(@compression)
    copy.copy_state_from(@min, @max, @total_weight, @centroids.dup, @buffer.dup)
    copy
  end

  # Returns `true` if `other` has the same compression, bounds, weight, and
  # compressed centroids.
  def ==(other : TDigest) : Bool
    return true if same?(other)
    compress!
    other.compress!
    @compression == other.compression &&
      @total_weight == other.count &&
      @min == other.min &&
      @max == other.max &&
      @centroids == other.centroids_internal
  end

  # Compact little-endian `"TDG1"` binary encoding:
  # `[MAGIC:u32][compression:f64][min:f64][max:f64][total_weight:f64][n:u32]([mean:f64][weight:f64])*`
  def serialize : Bytes
    compress!
    io = IO::Memory.new(HEADER_SIZE + @centroids.size * 16)
    io.write_bytes(MAGIC, IO::ByteFormat::LittleEndian)
    io.write_bytes(@compression, IO::ByteFormat::LittleEndian)
    io.write_bytes(@min, IO::ByteFormat::LittleEndian)
    io.write_bytes(@max, IO::ByteFormat::LittleEndian)
    io.write_bytes(@total_weight, IO::ByteFormat::LittleEndian)
    io.write_bytes(@centroids.size.to_u32, IO::ByteFormat::LittleEndian)
    @centroids.each do |c|
      io.write_bytes(c.mean, IO::ByteFormat::LittleEndian)
      io.write_bytes(c.weight, IO::ByteFormat::LittleEndian)
    end
    io.to_slice
  end

  # Deserializes a `"TDG1"` binary payload produced by `#serialize`.
  # Raises `TDigest::Error` on truncated, corrupted, or invalid payloads.
  def self.deserialize(bytes : Bytes) : TDigest
    if bytes.size < HEADER_SIZE
      raise Error.new("Truncated TDigest payload: expected at least #{HEADER_SIZE} bytes, got #{bytes.size}")
    end

    io = IO::Memory.new(bytes, writable: false)
    magic = io.read_bytes(UInt32, IO::ByteFormat::LittleEndian)
    raise Error.new("Invalid TDigest magic: 0x#{magic.to_s(16)}") unless magic == MAGIC

    compression = io.read_bytes(Float64, IO::ByteFormat::LittleEndian)
    if compression <= 0.0 || compression.nan? || compression.infinite?
      raise Error.new("Invalid TDigest compression: #{compression}")
    end

    min_v = io.read_bytes(Float64, IO::ByteFormat::LittleEndian)
    max_v = io.read_bytes(Float64, IO::ByteFormat::LittleEndian)
    if min_v.nan? || max_v.nan?
      raise Error.new("Invalid TDigest bounds: min=#{min_v}, max=#{max_v}")
    end

    total_w = io.read_bytes(Float64, IO::ByteFormat::LittleEndian)
    if total_w < 0.0 || total_w.nan? || total_w.infinite?
      raise Error.new("Invalid TDigest total weight: #{total_w}")
    end

    n_u32 = io.read_bytes(UInt32, IO::ByteFormat::LittleEndian)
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

    td = new(compression)
    td.load_state(min_v, max_v, total_w, n_u32.to_i32, io)
    td
  end

  protected def copy_state_from(
    min_v : Float64,
    max_v : Float64,
    total_w : Float64,
    centroids : Array(Centroid),
    buffer : Array(Centroid),
  ) : Nil
    @min = min_v
    @max = max_v
    @total_weight = total_w
    @centroids = centroids
    @buffer = buffer
  end

  protected def load_state(min_v : Float64, max_v : Float64, total_w : Float64, n : Int32, io : IO) : Nil
    @min = min_v
    @max = max_v
    @total_weight = total_w
    @centroids = Array(Centroid).new(n) do
      m = io.read_bytes(Float64, IO::ByteFormat::LittleEndian)
      w = io.read_bytes(Float64, IO::ByteFormat::LittleEndian)
      if m.nan? || m.infinite? || w <= 0.0 || w.nan? || w.infinite?
        raise Error.new("Invalid TDigest centroid: mean=#{m}, weight=#{w}")
      end
      Centroid.new(m, w)
    end
  end

  protected def centroids_internal : Array(Centroid)
    @centroids
  end

  private def scale_k(q : Float64) : Float64
    clamped = q < 0.0 ? 0.0 : (q > 1.0 ? 1.0 : q)
    (@compression / (2.0 * Math::PI)) * Math.asin(2.0 * clamped - 1.0)
  end

  private def scale_q(k : Float64) : Float64
    max_k = @compression * 0.25
    return 1.0 if k >= max_k
    return 0.0 if k <= -max_k
    (Math.sin(2.0 * Math::PI * k / @compression) + 1.0) * 0.5
  end
end
