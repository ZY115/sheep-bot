#pragma once
#ifdef ACTOR_DETAILS
#include "relay.hpp"
namespace descriptions=relay;
using Supplement=relay::Prior;
#else
#ifdef MOVE_WINDOW
#include "window.hpp"
namespace descriptions=movement;
#else
#include "expanded.hpp"
namespace descriptions=response;
#endif
using Supplement=draws::Model;
#endif
