using Cxx = import "/include/c++.capnp";
$Cxx.namespace("cereal");

@0xb526ba661d550a59;

# custom.capnp: a home for empty structs reserved for custom forks
# These structs are guaranteed to remain reserved and empty in mainline
# cereal, so use these if you want custom events in your fork.

# DO rename the structs
# DON'T change the identifier (e.g. @0x81c2f05a394cf4af)

# the route as the Parallax head reads it, made by mapsd. Not valid = the head runs without a map
struct NavModelInput @0x81c2f05a394cf4af {
  feature @0 :List(Float32);  # what the head reads
  numbers @1 :List(Float32);  # modeld/parallax/navinput.py numbers()
  picture @2 :Data;  # modeld/parallax/navinput.py nav_input(), zlib
  targetMonoTime @3 :UInt64;  # the time the car's place is calculated for
  renderTime @4 :Float32;  # s
  roadsOnly @5 :Bool;  # no destination, or off the route: the head reads the roads around the car, a route in the picture is only for the screen
}

# what the driver says to the search on the device. Never logged: a destination can be a private address
struct Dictation @0xaedffd8f31e7b55d {
  session @0 :Int64;  # from the param that asked for it
  state @1 :State;
  text @2 :Text;  # the words so far

  enum State {
    loading @0;
    listening @1;
    done @2;
    failed @3;
  }
}

struct CustomReserved2 @0xf35cc4560bbf6ec2 {
}

struct CustomReserved3 @0xda96579883444c35 {
}

struct CustomReserved4 @0x80ae746ee2596b11 {
}

struct CustomReserved5 @0xa5cd762cd951a455 {
}

struct CustomReserved6 @0xf98d843bfd7004a3 {
}

struct CustomReserved7 @0xb86e6369214c01c8 {
}

struct CustomReserved8 @0xf416ec09499d9d19 {
}

struct CustomReserved9 @0xa1680744031fdb2d {
}

struct CustomReserved10 @0xcb9fd56c7057593a {
}

struct CustomReserved11 @0xc2243c65e0340384 {
}

struct CustomReserved12 @0x9ccdc8676701b412 {
}

struct CustomReserved13 @0xcd96dafb67a082d0 {
}

struct CustomReserved14 @0xb057204d7deadf3f {
}

struct CustomReserved15 @0xbd443b539493bc68 {
}

struct CustomReserved16 @0xfc6241ed8877b611 {
}

struct CustomReserved17 @0xa30662f84033036c {
}

struct CustomReserved18 @0xc86a3d38d13eb3ef {
}

struct CustomReserved19 @0xa4f1eb3323f5f582 {
}
